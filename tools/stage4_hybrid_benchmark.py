"""Prepare and run the report-only Stage 4 controller comparison.

No training, checkpoint promotion, or acceptance-threshold changes happen here.
The final profile split is reserved for evaluation and must never be used for
CNN fitting or checkpoint selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from scipy.stats import t as student_t

import closed_loop as CL
import ode_regulators as R
import ode_scenarios as Sc
import plant_equations as O
from config import DELTA, G, IDLE_THRESHOLD, N_PARAMS, T_START, T_TOTAL
from gui.ahp_weights import weighted_k
from hybrid_controller import PIDCNNResidual as HybridPID, zero_initialize_residual_head
from plant_batch import PlantBatch
from tools.scalability_profiles import stage4_profile_registry
from tools.spc_shadow import (CONFIDENCE_LEVEL, LAMBDA_GRID, TARGET_FALSE_EPISODE_RATE,
                              PROVISIONAL_DESIGN_LIMIT, calibrate_limit, episode_alarm_recovery,
                              ewma_statistic, select_lambda)
from tools.validate_graphs import gate as official_gate, metrics as acceptance_metrics
from tools.validate_k import wilson_interval

SCENARIOS = ('S1', 'S2', 'S3', 'S4')
SCENARIO_INDEX = {name: index for index, name in enumerate(SCENARIOS)}
SPLITS = ('train', 'validation', 'final', 'control')
POLICY_NAMES = ('pid_shaft_fixed', 'pid_profile_retuned', 'mpc_shaft_fixed',
                'mpc_profile_retuned', 'cnn_frozen_standalone', 'pid_shaft_cnn_residual')
DEFAULT_JSON = os.path.join(ROOT, 'diagnostics', 'stage4_hybrid_benchmark.json')
DEFAULT_CSV = os.path.join(ROOT, 'diagnostics', 'stage4_hybrid_benchmark.csv')
SCHEDULE_LIMIT = 1.0
RESIDUAL_ALPHA = 0.25
RESIDUAL_AMPLITUDE_LIMIT = 0.10
RESIDUAL_LOCAL_GAIN_LIMIT = 0.25
EWMA_LAMBDA = 0.30
EWMA_DWELL = 9
CALIBRATION_SEED = 8_100_000
DESIGN_SEED = 8_200_000
EVALUATION_SEED = 8_300_000
DEFAULT_EVALUATION_REPLICATES = 40
MIN_INFERENCE_REPLICATES = 30
PAIRED_METRICS = ('IAE', 'static', 'Ts', 'OS', 'FA')


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def profile_fingerprint(profile):
    """Stable fingerprint for the actual ODE parameters and delay in a profile."""
    payload = {'multipliers': profile.get('multipliers', {}),
               'delay': int(profile['actuator_delay_ticks']),
               'params': {key: np.asarray(value).tolist()
                          for key, value in sorted(profile['P'].items())}}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def apply_amplitude_and_slew(command, previous, amplitude_limit=1.0, du_limit=SCHEDULE_LIMIT):
    """Common actuator envelope; first clip |u|, then clip |Δu|."""
    command = np.asarray(command, dtype=float)
    previous = np.asarray(previous, dtype=float)
    if (command.shape != previous.shape or not np.isfinite(command).all()
            or not np.isfinite(previous).all() or amplitude_limit <= 0.0 or du_limit <= 0.0):
        raise ValueError('commands must be finite/equal-shaped and limits must be positive')
    bounded = np.clip(command, -amplitude_limit, amplitude_limit)
    return np.clip(previous + np.clip(bounded - previous, -du_limit, du_limit),
                   -amplitude_limit, amplitude_limit)


class DelayedActuator:
    """Apply a discrete command delay and identical |u|/|du| hardware limits."""
    def __init__(self, controller, delay_ticks=0, amplitude_limit=1.0, du_limit=SCHEDULE_LIMIT):
        if int(delay_ticks) < 0:
            raise ValueError('delay_ticks must be non-negative')
        self.controller = controller
        self.delay_ticks = int(delay_ticks)
        self.amplitude_limit = float(amplitude_limit)
        self.du_limit = float(du_limit)

    def reset(self, batch_size):
        self.controller.reset(batch_size)
        self.queue = [np.zeros((batch_size, N_PARAMS)) for _ in range(self.delay_ticks)]
        self.applied = np.zeros((batch_size, N_PARAMS))

    def act(self, N, t=0):
        requested = np.asarray(self.controller.act(N, t), dtype=float)
        if requested.shape != self.applied.shape or not np.isfinite(requested).all():
            raise ValueError('controller returned invalid command shape or values')
        requested = np.clip(requested, -self.amplitude_limit, self.amplitude_limit)
        if self.delay_ticks:
            self.queue.append(requested.copy())
            requested = self.queue.pop(0)
        self.applied = apply_amplitude_and_slew(
            requested, self.applied, self.amplitude_limit, self.du_limit)
        return self.applied.copy()


class CNNResidual:
    """Bounded local actor correction; this is a limiter, not a stability proof."""
    def __init__(self, actor_critic, alpha=RESIDUAL_ALPHA,
                 amplitude_limit=RESIDUAL_AMPLITUDE_LIMIT,
                 local_gain_limit=RESIDUAL_LOCAL_GAIN_LIMIT, initialize_output=False):
        import torch

        if not 0.0 <= alpha <= 1.0 or amplitude_limit <= 0.0 or local_gain_limit <= 0.0:
            raise ValueError('residual alpha and limits must be non-negative/positive')
        self.torch = torch
        self.ac = actor_critic.cpu().float().eval()
        self.actor = getattr(self.ac, 'actor', self.ac)
        self.use_u_prev = bool(getattr(self.ac, 'use_u_prev', getattr(self.actor, 'use_u_prev', False)))
        from config_rl import RL_ARCH
        self.window = int(getattr(self.ac, 'hp', RL_ARCH).get('window', 32))
        if initialize_output:
            zero_initialize_residual_head(self.ac)
        self.alpha = float(alpha)
        self.amplitude_limit = float(amplitude_limit)
        self.local_gain_limit = float(local_gain_limit)
        self.last_limited_local_gain = None

    def reset(self, batch_size):
        self.history = np.zeros((batch_size, T_TOTAL, N_PARAMS), dtype=np.float32)
        self.last_limited_local_gain = np.zeros(batch_size, dtype=np.float32)

    def correction(self, N, t, u_prev):
        torch = self.torch
        from config_rl import RL

        self.history[:, t] = N
        # Match the trained actor's configured temporal window, not a hard-coded history length.
        window = self.window
        indices = np.maximum(np.arange(t - window + 1, t + 1), 0)
        features = torch.from_numpy(np.ascontiguousarray(
            (self.history[:, indices].transpose(0, 2, 1) - 0.5) * 2.0)).float().requires_grad_(True)
        previous = torch.as_tensor(u_prev, dtype=torch.float32).detach().requires_grad_(self.use_u_prev)
        empty = torch.zeros((len(N), 0), dtype=torch.float32)
        with torch.enable_grad():
            raw = self.actor(features, empty, previous if self.use_u_prev else None)
            delta = RL['HEAD']['DU_MAX'] * torch.tanh(raw)
            jacobian_norm_sq = torch.zeros(len(N), dtype=torch.float32)
            for channel in range(N_PARAMS):
                inputs = (features, previous) if self.use_u_prev else (features,)
                grads = torch.autograd.grad(delta[:, channel].sum(), inputs,
                                            retain_graph=channel + 1 < N_PARAMS)
                jacobian_norm_sq += grads[0].reshape(len(N), -1).square().sum(dim=1)
                if self.use_u_prev:
                    jacobian_norm_sq += grads[1].square().sum(dim=1)
            local_norm = torch.sqrt(jacobian_norm_sq)
            scale = torch.clamp(self.local_gain_limit / local_norm.clamp_min(1e-12), max=1.0)
            self.last_limited_local_gain = (local_norm * scale).detach().numpy()
            correction = (self.alpha * delta * scale[:, None]).detach().numpy()
        return np.clip(correction, -self.amplitude_limit, self.amplitude_limit)


def make_fresh_residual_actor():
    """Create a fresh, zero-output actor without loading any standalone checkpoint."""
    from config_rl import RL_ARCH
    from rl_core_ode import ChannelNet

    actor = ChannelNet(RL_ARCH, 0, use_u_prev=bool(RL_ARCH.get('use_u_prev', False)))
    return zero_initialize_residual_head(actor)


class StandaloneCNN:
    """Numpy-facing deterministic actor wrapper using the production action transform."""
    def __init__(self, actor_critic):
        from rl_core_ode import RLRegulator
        self.controller = RLRegulator(actor_critic)

    def reset(self, batch_size):
        self.controller.reset(batch_size)

    def act(self, N, t=0):
        return self.controller.act(N, t)


@dataclass
class SPCReference:
    mean: np.ndarray
    sigma: np.ndarray
    limit: float
    calibration: dict
    lam: float = EWMA_LAMBDA


def _measured_k(N):
    return G + weighted_k(np.asarray(N, dtype=float) - G)


def _true_k(Y_TRUE):
    from plant_batch import S_MIN
    error = 0.5 * np.tanh(np.asarray(Y_TRUE, dtype=float) / (2.0 * S_MIN))
    return G + weighted_k(error)


def calibrate_spc_reference(profile, episodes=1000, seed=CALIBRATION_SEED,
                            design_episodes=32, design_seed=DESIGN_SEED,
                            max_episode_rate=TARGET_FALSE_EPISODE_RATE):
    """Choose lambda on design episodes and calibrate L on disjoint quiet S4 episodes."""
    if episodes < 1:
        raise ValueError('calibration episodes must be positive')
    if design_episodes < 1:
        raise ValueError('design episodes must be positive')
    mean_k = _open_loop_k(profile, 'S4', episodes, seed).mean(axis=0)
    sigma_k = (_open_loop_k(profile, 'S4', episodes, seed + 1_000_000).std(axis=0, ddof=1)
               if episodes > 1 else np.zeros(T_TOTAL))
    design_k = np.stack([_open_loop_k(profile, name, design_episodes,
                                      design_seed + SCENARIO_INDEX[name] * 100_000)
                         for name in ('S1', 'S2', 'S3')])
    onsets = np.asarray([_onset(Sc.scenario(name)) for name in ('S1', 'S2', 'S3')])
    lam, lambda_scores = select_lambda(
        design_k, mean_k, sigma_k, onsets, candidates=LAMBDA_GRID,
        provisional_limit=PROVISIONAL_DESIGN_LIMIT)
    maxima_k = _open_loop_k(profile, 'S4', episodes, seed + 2_000_000)
    statistics = ewma_statistic(maxima_k, mean_k, sigma_k, lam)
    limit, calibration = calibrate_limit(np.abs(statistics).max(axis=1), max_episode_rate)
    calibration['limit_calibration_seed'] = int(seed + 2_000_000)
    calibration['mean_sigma_reference_seed'] = int(seed)
    calibration['lambda_design_seed'] = int(design_seed)
    calibration['lambda_design_episodes_per_scenario'] = int(design_episodes)
    calibration['lambda_design_scores'] = lambda_scores
    return SPCReference(mean_k, sigma_k, limit, calibration, float(lam))


def _open_loop_k(profile, scenario, episodes, seed):
    """Vectorized S4 or open-loop S1-S3 rollout for SPC design/calibration only."""
    P = profile['P']
    batch_P = {key: np.broadcast_to(value, (episodes,) + value.shape[1:]).copy()
               for key, value in P.items()}
    D = np.repeat(Sc.scenario(scenario), episodes, axis=0)
    noise = np.random.default_rng(seed).standard_normal((episodes, T_TOTAL, N_PARAMS))
    env = PlantBatch(batch_P, D, noise)
    zero = np.zeros((episodes, N_PARAMS))
    for _ in range(T_TOTAL - 1):
        env.step(zero)
    return G + weighted_k(env.N - G)


def summarize_spc(k_measured, reference, onset, is_quiet=False):
    statistic = ewma_statistic(np.asarray(k_measured)[None, :], reference.mean,
                               reference.sigma, reference.lam)[0]
    recovery = episode_alarm_recovery(statistic, reference.limit,
                                      onset=0 if is_quiet else min(int(onset), T_TOTAL - 1),
                                      dwell=EWMA_DWELL)
    excursion = bool(np.any(np.abs(np.asarray(k_measured) - G) > DELTA))
    return {
        'raw_k_any_outside_band': excursion,
        'raw_k_outside_tick_fraction': float(np.mean(np.abs(k_measured - G) > DELTA)),
        'ewma_lambda': float(reference.lam), 'ewma_limit_report_only': float(reference.limit),
        'ewma_signal': bool(recovery['signal_episodes']),
        'ewma_signal_tick': recovery['first_signal_tick'][0],
        'ewma_recovered_and_stayed_in_control': bool(recovery['recovered_and_stayed_in_control']),
        'ewma_recovery_tick': recovery['recovery_tick'][0],
        'ewma_recovery_delay_ticks': (None if recovery['mean_recovery_delay_ticks'] is None
                                      else float(recovery['mean_recovery_delay_ticks'])),
        'ewma_dwell_ticks': EWMA_DWELL,
    }


def _pid(gains):
    values = ({key: getattr(gains, key) for key in ('kp', 'ki', 'kd')}
              if isinstance(gains, R.PID) else gains)
    return R.PID(values['kp'], values['ki'], values['kd'], du_limit=SCHEDULE_LIMIT)


def _gains_dict(pid):
    return {key: np.asarray(getattr(pid, key)).tolist() for key in ('kp', 'ki', 'kd')}


def _load_base_pid():
    path = os.path.join(ROOT, 'tuned', 'pid_ode.json')
    with open(path, encoding='utf-8') as stream:
        data = json.load(stream)
    return {key: np.asarray(data[key], dtype=float) for key in ('kp', 'ki', 'kd')}, path


def _onset(disturbance):
    active = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
    return int(active[0]) if active.size else T_START


def _controller_set(profile, fixed_pid, retuned_pid, base_params, cnn_actor, residual_actor=None):
    product = profile.get('product', O.BASE_PRODUCT)
    P = profile['P']
    shaft_pid = _pid(fixed_pid)
    retuned = _pid(retuned_pid)
    shaft_mpc = R.MPC(O.BASE_PRODUCT, P=base_params)
    matched_mpc = R.MPC(product, P=P)
    policies = {
        'pid_shaft_fixed': shaft_pid,
        'pid_profile_retuned': retuned,
        'mpc_shaft_fixed': shaft_mpc,
        'mpc_profile_retuned': matched_mpc,
    }
    if cnn_actor is not None:
        import copy
        policies['cnn_frozen_standalone'] = StandaloneCNN(copy.deepcopy(cnn_actor))
    if residual_actor is not None:
        import copy
        policies['pid_shaft_cnn_residual'] = HybridPID(
            _pid(fixed_pid), CNNResidual(copy.deepcopy(residual_actor)))
    return {name: DelayedActuator(policy, profile['actuator_delay_ticks'])
            for name, policy in policies.items()}


def _run_episode(profile, disturbance, seed, controller):
    noise = np.random.default_rng(seed).standard_normal((1, T_TOTAL, N_PARAMS))
    delayed = disturbance
    env = CL.simulate_batch(O.BASE_PRODUCT, delayed, noise, controller, P=profile['P'])
    return env


def _episode_result(env):
    return SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])


def _scenario_metrics(profile, scenario, env, reference):
    disturbance = Sc.scenario(scenario)
    result = _episode_result(env)
    metrics = acceptance_metrics(result, disturbance, profile.get('product', O.BASE_PRODUCT), P=profile['P'])
    error = np.asarray(env.Y_TRUE[0])
    iae = float(np.abs(error[T_START:]).sum())
    measured_k = _measured_k(env.N[0])
    true_k = _true_k(env.Y_TRUE[0])
    spc = summarize_spc(measured_k, reference, _onset(disturbance), is_quiet=scenario == 'S4')
    quiet = scenario == 'S4'
    return {
        **metrics,
        'IAE': iae,
        'true_K_max_abs_error': float(np.max(np.abs(true_k - G))),
        'measured_K_max_abs_error': float(np.max(np.abs(measured_k - G))),
        'SPC': spc,
        'official_absolute_gate': all(check[-1] for check in official_gate(scenario, metrics)),
    }


def _seed(base, profile_index, scenario, replicate):
    return int(base + profile_index * 100_000 + SCENARIO_INDEX[scenario] * 1_000 + replicate)


def run_benchmark(splits=('train', 'validation', 'final', 'control'),
                  eval_replicates=DEFAULT_EVALUATION_REPLICATES,
                  calibration_episodes=1000, pid_candidates=128,
                  weights_path=None, calibration_seed=CALIBRATION_SEED,
                  design_seed=DESIGN_SEED, evaluation_seed=EVALUATION_SEED,
                  selected_scenarios=SCENARIOS, residual_actor=None):
    """Run paired, report-only profile/scenario evaluations; never trains a CNN."""
    if not eval_replicates or eval_replicates < 1 or pid_candidates < 1:
        raise ValueError('replicates and PID candidates must be positive')
    if any(split not in SPLITS for split in splits) or not splits:
        raise ValueError(f'splits must be a non-empty subset of {SPLITS}')
    if any(name not in SCENARIOS for name in selected_scenarios):
        raise ValueError(f'scenarios must be selected from {SCENARIOS}')

    registry = stage4_profile_registry()
    profiles = [(split, item) for split in splits for item in registry[split].values()]
    fixed_pid, fixed_pid_path = _load_base_pid()
    base_params = O.product_params(O.BASE_PRODUCT, 1)
    if weights_path:
        import rl_trainer
        _, cnn_ac = rl_trainer.load(weights_path)
        cnn_ac = cnn_ac.cpu().float().eval()
    else:
        cnn_ac = None

    profile_setups, records = {}, []
    for profile_index, (split, profile) in enumerate(profiles):
        name, P = profile['name'], profile['P']
        profile_key = f'{split}/{name}'
        design_pid_seed = int(design_seed + profile_index)
        retuned_pid = R.tune_pid_for_params(P, n_cand=pid_candidates, seed=design_pid_seed)
        profile_setups[profile_key] = {
            'split': split, 'profile_sha256': profile_fingerprint(profile),
            'actuator_delay_ticks': int(profile['actuator_delay_ticks']),
            'fixed_pid_source': os.path.relpath(fixed_pid_path, ROOT),
            'retuned_pid_design_seed': design_pid_seed,
            'retuned_pid_candidates': int(pid_candidates),
            'retuned_pid_gains': _gains_dict(retuned_pid),
            'cnn_training_exposure': profile.get('cnn_training_exposure'),
            'rationale': profile.get('rationale'),
        }
        reference = calibrate_spc_reference(
            profile, calibration_episodes, calibration_seed + profile_index * 10_000,
            design_seed=design_seed + profile_index * 10_000)
        profile_setups[profile_key]['spc_reference'] = {
            'calibration_seed_block': calibration_seed + profile_index * 10_000,
            'episodes_per_s4_block': int(calibration_episodes), 'mean_k_by_tick': reference.mean.tolist(),
            'sigma_k_by_tick': reference.sigma.tolist(), 'limit_report_only': reference.limit,
            'calibration_summary': reference.calibration,
            'lambda': reference.lam, 'lambda_selection': 'S1-S3 design split, provisional fixed design limit; not selected on evaluation records',
        }
        controllers = _controller_set(profile, fixed_pid, retuned_pid, base_params, cnn_ac, residual_actor)
        # The six requested systems are required for a comparison; without a
        # compatible actor, leave CNN rows explicitly missing rather than faking them.
        for scenario in selected_scenarios:
            disturbance = Sc.scenario(scenario)
            for replicate in range(eval_replicates):
                seed = _seed(evaluation_seed, profile_index, scenario, replicate)
                for policy_name in POLICY_NAMES:
                    if policy_name not in controllers:
                        records.append({
                            'split': split, 'profile': name, 'profile_sha256': profile_setups[profile_key]['profile_sha256'],
                            'scenario': scenario, 'replicate': replicate, 'seed': seed,
                            'controller': policy_name,
                            'status': ('SKIPPED_NO_CHECKPOINT' if policy_name == 'cnn_frozen_standalone'
                                       and cnn_ac is None else 'SKIPPED_NO_TRAINED_RESIDUAL'),
                        })
                        continue
                    # _run_episode() invokes reset() before every rollout, so
                    # these stateful controllers can be reused sequentially.
                    controller = controllers[policy_name]
                    env = _run_episode(profile, disturbance, seed, controller)
                    result = _scenario_metrics(profile, scenario, env, reference)
                    record = {
                        'split': split, 'profile': name,
                        'profile_sha256': profile_setups[profile_key]['profile_sha256'],
                        'scenario': scenario, 'replicate': replicate, 'seed': seed,
                        'controller': policy_name, 'status': 'evaluated', **result,
                    }
                    records.append(record)
    aggregates = aggregate_records(records)
    return {
        'study': 'Stage 4 report-only zero-shot transfer and bounded CNN residual benchmark',
        'protocol_version': 1,
        'splits': list(splits), 'scenarios': list(selected_scenarios),
        'evaluation_replicates': int(eval_replicates),
        'paired_inference': {
            'target_replicates': DEFAULT_EVALUATION_REPLICATES,
            'minimum_for_planned_inference': MIN_INFERENCE_REPLICATES,
            'actual_sample_adequate': bool(eval_replicates >= MIN_INFERENCE_REPLICATES),
            'confidence_level': 0.95,
            'interval': 'two-sided paired Student-t confidence interval over per-seed differences',
            'noninferiority_margin': None,
            'noninferiority_status': 'NOT_EVALUATED_MARGIN_REQUIRES_SUPERVISOR_APPROVAL',
        },
        'seed_blocks': {'spc_calibration': int(calibration_seed), 'pid_design': int(design_seed),
                        'evaluation': int(evaluation_seed), 'blocks_are_disjoint': True},
        'controllers': list(POLICY_NAMES),
        'controller_definitions': {
            'pid_shaft_fixed': 'base-product PID gains from tuned/pid_ode.json, no profile retuning',
            'pid_profile_retuned': 'profile-matched PID tuned on separate deterministic design seed; not CNN training data',
            'mpc_shaft_fixed': 'MPC model/nominal recipe from shaft applied to evaluation profile',
            'mpc_profile_retuned': 'MPC model from the exact profile parameters',
            'cnn_frozen_standalone': 'deterministic actor from supplied checkpoint; zero-shot, no fine-tuning',
            'pid_shaft_cnn_residual': 'shaft PID plus separately supplied, residual-trained CNN; standalone checkpoint is never reused as residual initialization',
        },
        'actuator_limits': {'abs_u': 1.0, 'abs_du': SCHEDULE_LIMIT,
                            'delay_applied_equally_to_all_six': True},
        'hybrid_residual_design_not_approved': {
            'formula': 'u = sat_and_slew(u_pid(shaft) + alpha * r_CNN)',
            'alpha': RESIDUAL_ALPHA, 'amplitude_limit': RESIDUAL_AMPLITUDE_LIMIT,
            'local_jacobian_frobenius_limit': RESIDUAL_LOCAL_GAIN_LIMIT,
            'limitation': 'pointwise local Jacobian cap with stop-gradient scaling; not a global Lipschitz or stability certificate',
            'initialization': 'fresh actor with zeroed fc2 and skip lin output layers; currently no trained residual actor is supplied',
        },
        'spc_protocol': {
            'official_raw_K_gate_modified': False,
            'ewma_status': 'report_only_shadow; no checkpoint selection or PASS decision',
            'lambda': EWMA_LAMBDA, 'lambda_design_grid': list(LAMBDA_GRID),
            'limit_calibration_target': TARGET_FALSE_EPISODE_RATE,
            'limit_calibration_confidence': CONFIDENCE_LEVEL,
            'calibration': 'per-profile quiet S4 reference on calibration seeds; evaluation uses disjoint seeds',
            'lambda_selection': 'minimize design-set mean S1-S3 detection delay over the predeclared lambda grid at provisional design limit 3.0',
            'limit_calibration': 'independent S4 calibration block; Wilson upper bound at target 5%',
            'statistic': 'two-sided variance-standardized EWMA of time-varying weighted measured K',
            'recovery': f'first post-signal tick followed by {EWMA_DWELL} in-control ticks and no later signal',
            'noise_and_true_K': 'raw measured K, raw excursions, true K, and shadow signals are retained separately',
        },
        'relative_acceptance_margins': {
            'status': 'NOT_APPROVED; no m values or relative PASS status computed',
            'comparators': 'fixed shaft PID as lower baseline; best profile-matched PID/MPC as performance references',
            'required_decision': 'supervisor must approve per-metric margins and aggregation before using final split for selection',
        },
        'checkpoint': None if not weights_path else {
            'path': os.path.relpath(os.path.abspath(weights_path), ROOT),
            'sha256': _file_sha256(weights_path), 'training_provenance_verified': False,
        },
        'hybrid_residual_checkpoint': None if residual_actor is None else {
            'training_provenance_verified': False,
            'note': 'caller-supplied actor metadata is not attached; do not use for acceptance without a verified provenance record',
        },
        'profile_setups': profile_setups,
        'records': records,
        'summary': aggregates,
        'paired_comparisons': paired_comparisons(records),
        'selection_and_training': {'cnn_training_started': False, 'checkpoint_selection_performed': False,
                                   'production_checkpoint_modified': False,
                                   'final_split_used_for_training_or_selection': False},
        'limitations': [
            'All stress profiles are synthetic what-if parameter sets and are not calibrated to measured plant data.',
            'The existing checkpoint training provenance is not inferred from its filename; supply independently verified provenance.',
            'MPC comparisons are local model-based baselines, not a certified optimal controller.',
            'EWMA is report-only and does not replace the unchanged raw-K acceptance gate.',
        ],
    }


def aggregate_records(records):
    """Paired profile/scenario/controller summaries and episode-level Wilson bounds."""
    grouped = {}
    for row in records:
        if row.get('status') != 'evaluated':
            continue
        key = (row['split'], row['profile'], row['profile_sha256'], row['scenario'], row['controller'])
        grouped.setdefault(key, []).append(row)
    summaries = []
    metrics = ('IAE', 'static', 'static_K', 'static_ch', 'Ts', 'OS', 'FA', 'max_u',
               'true_K_max_abs_error', 'measured_K_max_abs_error')
    for key, rows in grouped.items():
        raw_events = sum(bool(row['SPC']['raw_k_any_outside_band']) for row in rows)
        spc_events = sum(bool(row['SPC']['ewma_signal']) for row in rows)
        spc_recovered = sum(bool(row['SPC']['ewma_recovered_and_stayed_in_control']) for row in rows)
        raw_ci = wilson_interval(raw_events, len(rows))
        spc_ci = wilson_interval(spc_events, len(rows))
        summaries.append({
            'split': key[0], 'profile': key[1], 'profile_sha256': key[2],
            'scenario': key[3], 'controller': key[4], 'episodes': len(rows),
            'means': {metric: float(np.mean([row[metric] for row in rows])) for metric in metrics},
            'raw_k_excursion_episodes': raw_events,
            'raw_k_excursion_fraction': float(raw_events / len(rows)),
            'raw_k_wilson_ucb95': float(raw_ci[1]),
            'ewma_signal_episodes': spc_events,
            'ewma_signal_fraction': float(spc_events / len(rows)),
            'ewma_wilson_ucb95': float(spc_ci[1]),
            'ewma_recovery_fraction': float(spc_recovered / len(rows)),
            'official_absolute_gate_pass_fraction': float(np.mean([row['official_absolute_gate'] for row in rows])),
        })
    return summaries


def _mean_t_interval(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        return {'n': int(values.size), 'mean': None, 'sd': None, 'ci95': [None, None]}
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if values.size > 1 else None
    if values.size < 2:
        interval = [None, None]
    else:
        half = float(student_t.ppf((1.0 + confidence) / 2.0, values.size - 1) * sd / np.sqrt(values.size))
        interval = [mean - half, mean + half]
    return {'n': int(values.size), 'mean': mean, 'sd': sd, 'ci95': interval}


def paired_comparisons(records):
    """Summarize seed-paired hybrid deltas and gap closure without selecting margins."""
    grouped = {}
    for row in records:
        if row.get('status') != 'evaluated':
            continue
        group_key = (row['split'], row['profile'], row['profile_sha256'], row['scenario'])
        pair_key = (row['replicate'], row['seed'])
        grouped.setdefault(group_key, {}).setdefault(pair_key, {})[row['controller']] = row

    result = []
    for group_key, pairs in grouped.items():
        deltas = {metric: [] for metric in PAIRED_METRICS}
        gap_closure = []
        paired_n = 0
        gap_eligible = 0
        for controllers in pairs.values():
            fixed = controllers.get('pid_shaft_fixed')
            hybrid = controllers.get('pid_shaft_cnn_residual')
            retuned = controllers.get('pid_profile_retuned')
            if fixed is None or hybrid is None:
                continue
            paired_n += 1
            for metric in PAIRED_METRICS:
                deltas[metric].append(float(hybrid[metric]) - float(fixed[metric]))
            if retuned is not None:
                denominator = float(fixed['IAE']) - float(retuned['IAE'])
                if denominator > 1e-12:
                    gap_eligible += 1
                    gap_closure.append((float(fixed['IAE']) - float(hybrid['IAE'])) / denominator)

        difference_stats = {metric: _mean_t_interval(values) for metric, values in deltas.items() if values}
        control = group_key[0] == 'control'
        noninferiority = {
            metric: {
                'margin': None,
                'rule': 'upper bound of paired 95% CI for (hybrid - fixed shaft PID) <= supervisor-approved margin',
                'status': 'NOT_EVALUATED_MARGIN_REQUIRES_SUPERVISOR_APPROVAL',
            }
            for metric in PAIRED_METRICS
        } if control else None
        result.append({
            'split': group_key[0], 'profile': group_key[1], 'profile_sha256': group_key[2],
            'scenario': group_key[3], 'paired_replicates': paired_n,
            'inference_sample_adequate': bool(paired_n >= MIN_INFERENCE_REPLICATES),
            'paired_differences_hybrid_minus_fixed_pid': difference_stats,
            'control_noninferiority': noninferiority,
            'gap_closure_hybrid_vs_retuned_pid': {
                **_mean_t_interval(gap_closure),
                'formula': '(IAE_fixed_shaft_PID - IAE_hybrid) / (IAE_fixed_shaft_PID - IAE_retuned_PID)',
                'eligible_positive_baseline_gap_pairs': gap_eligible,
                'status': 'ESTIMATED' if gap_closure else 'UNDEFINED_NO_POSITIVE_PID_RETUNING_GAP',
            },
        })
    return result


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_report(report, json_path=DEFAULT_JSON, csv_path=DEFAULT_CSV):
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(json_path, 'w', encoding='utf-8', newline='') as stream:
        json.dump(_jsonable(report), stream, ensure_ascii=False, indent=2, allow_nan=False)
    columns = ('split', 'profile', 'profile_sha256', 'scenario', 'replicate', 'seed', 'controller', 'status',
               'IAE', 'static', 'Ts', 'OS', 'FA', 'max_u', 'raw_k_any_outside_band', 'raw_k_outside_tick_fraction',
               'ewma_signal', 'ewma_signal_tick', 'ewma_recovered_and_stayed_in_control', 'ewma_recovery_tick',
               'true_K_max_abs_error', 'measured_K_max_abs_error', 'official_absolute_gate')
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in report['records']:
            flat = dict(row)
            flat.update(row.get('SPC', {}))
            writer.writerow(flat)
    paired_path = os.path.splitext(csv_path)[0] + '_paired.csv'
    with open(paired_path, 'w', encoding='utf-8-sig', newline='') as stream:
        columns = ('split', 'profile', 'profile_sha256', 'scenario', 'paired_replicates',
                   'inference_sample_adequate', 'metric', 'paired_difference_mean', 'paired_difference_sd',
                   'paired_difference_ci95_low', 'paired_difference_ci95_high', 'noninferiority_margin',
                   'noninferiority_status', 'gap_closure_mean', 'gap_closure_ci95_low', 'gap_closure_ci95_high',
                   'gap_closure_eligible_pairs')
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for comparison in report.get('paired_comparisons', []):
            gap = comparison['gap_closure_hybrid_vs_retuned_pid']
            for metric, stats in comparison['paired_differences_hybrid_minus_fixed_pid'].items():
                ni = (comparison.get('control_noninferiority') or {}).get(metric, {})
                writer.writerow({
                    'split': comparison['split'], 'profile': comparison['profile'],
                    'profile_sha256': comparison['profile_sha256'], 'scenario': comparison['scenario'],
                    'paired_replicates': comparison['paired_replicates'],
                    'inference_sample_adequate': comparison['inference_sample_adequate'], 'metric': metric,
                    'paired_difference_mean': stats['mean'], 'paired_difference_sd': stats['sd'],
                    'paired_difference_ci95_low': stats['ci95'][0], 'paired_difference_ci95_high': stats['ci95'][1],
                    'noninferiority_margin': ni.get('margin'), 'noninferiority_status': ni.get('status'),
                    'gap_closure_mean': gap['mean'], 'gap_closure_ci95_low': gap['ci95'][0],
                    'gap_closure_ci95_high': gap['ci95'][1],
                    'gap_closure_eligible_pairs': gap['eligible_positive_baseline_gap_pairs'],
                })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', default=','.join(SPLITS))
    parser.add_argument('--scenarios', default=','.join(SCENARIOS))
    parser.add_argument('--replicates', type=int, default=DEFAULT_EVALUATION_REPLICATES,
                        help='paired evaluation seeds per profile/scenario (default 40; smaller values are smoke tests only)')
    parser.add_argument('--calibration-episodes', type=int, default=1000)
    parser.add_argument('--pid-candidates', type=int, default=128)
    parser.add_argument('--weights', default=None,
                        help='compatible frozen CNN checkpoint; omit to record CNN rows as skipped')
    parser.add_argument('--output-json', default=DEFAULT_JSON)
    parser.add_argument('--output-csv', default=DEFAULT_CSV)
    parser.add_argument('--seed-calibration', type=int, default=CALIBRATION_SEED)
    parser.add_argument('--seed-design', type=int, default=DESIGN_SEED)
    parser.add_argument('--seed-evaluation', type=int, default=EVALUATION_SEED)
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(
            splits=tuple(value.strip() for value in args.splits.split(',') if value.strip()),
            selected_scenarios=tuple(value.strip() for value in args.scenarios.split(',') if value.strip()),
            eval_replicates=args.replicates, calibration_episodes=args.calibration_episodes,
            pid_candidates=args.pid_candidates, weights_path=args.weights,
            calibration_seed=args.seed_calibration, design_seed=args.seed_design,
            evaluation_seed=args.seed_evaluation)
        write_report(report, args.output_json, args.output_csv)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        parser.error(str(error))
    evaluated = sum(row['status'] == 'evaluated' for row in report['records'])
    skipped = sum(row['status'].startswith('SKIPPED_') for row in report['records'])
    print(f"Records: {len(report['records'])}; evaluated={evaluated}; skipped CNN rows={skipped}")
    print(f"JSON: {os.path.abspath(args.output_json)}")
    print(f"CSV: {os.path.abspath(args.output_csv)}")
    print(f"Paired comparison CSV: {os.path.abspath(os.path.splitext(args.output_csv)[0] + '_paired.csv')}")
    print('No CNN training, checkpoint selection, production checkpoint modification, or threshold changes were performed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
