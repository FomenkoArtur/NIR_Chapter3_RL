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
from hybrid_controller import (PIDCNNResidual as HybridPID, RLSAdaptivePID,
                               zero_initialize_residual_head)
from plant_batch import PlantBatch
from tools.scalability_profiles import (measurement_noise, sensor_arguments,
                                        stage4_profile_registry)
from tools.spc_shadow import (CONFIDENCE_LEVEL, LAMBDA_GRID, TARGET_FALSE_EPISODE_RATE,
                              PROVISIONAL_DESIGN_LIMIT, calibrate_limit, episode_alarm_recovery,
                              ewma_statistic, select_lambda)
from tools.validate_graphs import gate as official_gate, metrics as acceptance_metrics
from tools.validate_k import wilson_interval

SCENARIOS = ('S1', 'S2', 'S3', 'S4')
SCENARIO_INDEX = {name: index for index, name in enumerate(SCENARIOS)}
SPLITS = ('train', 'validation', 'development', 'final', 'control')
POLICY_NAMES = ('pid_shaft_fixed', 'pid_profile_retuned', 'mpc_shaft_fixed',
                'mpc_profile_retuned', 'pid_shaft_rls_adaptive',
                'cnn_frozen_standalone', 'pid_shaft_cnn_residual')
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
MIN_PROFILE_CLUSTERS = 8
PAIRED_METRICS = ('IAE', 'static', 'Ts', 'OS', 'FA')
PAIRED_CANDIDATES = ('pid_shaft_rls_adaptive', 'pid_shaft_cnn_residual')
RLS_FORGETTING_FACTOR = 0.99
RLS_GAIN_SCALE_BOUNDS = (0.5, 2.0)
RLS_ADAPTATION_DEADBAND = 0.12
RLS_EXCITATION_MIN = 0.02
RLS_INITIAL_COVARIANCE = 100.0
RLS_REFERENCE_SEED = 8_250_000
PID_RETUNE_DESIGN_SEED = 30_000_000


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
               'actuator_lag_ticks': float(profile.get('actuator_lag_ticks', 0.0)),
               'sensor_model': profile.get('sensor_model'),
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
    """Apply command delay, first-order actuator lag, and |u|/|du| limits."""
    def __init__(self, controller, delay_ticks=0, amplitude_limit=1.0, du_limit=SCHEDULE_LIMIT,
                 lag_ticks=0.0):
        if int(delay_ticks) < 0 or int(delay_ticks) != delay_ticks:
            raise ValueError('delay_ticks must be a non-negative integer')
        if not np.isfinite(lag_ticks) or lag_ticks < 0.0:
            raise ValueError('lag_ticks must be finite and non-negative')
        self.controller = controller
        self.delay_ticks = int(delay_ticks)
        self.lag_ticks = float(lag_ticks)
        self.lag_decay = float(np.exp(-1.0 / self.lag_ticks)) if self.lag_ticks > 0.0 else 0.0
        self.amplitude_limit = float(amplitude_limit)
        self.du_limit = float(du_limit)

    def reset(self, batch_size):
        self.controller.reset(batch_size)
        self.queue = [np.zeros((batch_size, N_PARAMS)) for _ in range(self.delay_ticks)]
        self.lagged = np.zeros((batch_size, N_PARAMS))
        self.applied = np.zeros((batch_size, N_PARAMS))

    def act(self, N, t=0):
        requested = np.asarray(self.controller.act(N, t), dtype=float)
        if requested.shape != self.applied.shape or not np.isfinite(requested).all():
            raise ValueError('controller returned invalid command shape or values')
        requested = np.clip(requested, -self.amplitude_limit, self.amplitude_limit)
        if self.delay_ticks:
            self.queue.append(requested.copy())
            requested = self.queue.pop(0)
        if self.lag_ticks > 0.0:
            self.lagged = self.lag_decay * self.lagged + (1.0 - self.lag_decay) * requested
            requested = self.lagged
        self.applied = apply_amplitude_and_slew(
            requested, self.applied, self.amplitude_limit, self.du_limit)
        observe_applied = getattr(self.controller, 'observe_applied', None)
        if observe_applied is not None:
            observe_applied(self.applied)
        return self.applied.copy()


class CNNResidual:
    """Bounded local actor correction; this is a limiter, not a stability proof."""
    def __init__(self, actor_critic, alpha=RESIDUAL_ALPHA,
                 amplitude_limit=RESIDUAL_AMPLITUDE_LIMIT,
                 local_gain_limit=RESIDUAL_LOCAL_GAIN_LIMIT, initialize_output=False,
                 collect_diagnostics=False):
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
        self.collect_diagnostics = bool(collect_diagnostics)
        self.last_limited_local_gain = None
        self.diagnostic_samples = []

    def reset(self, batch_size):
        self.history = np.zeros((batch_size, T_TOTAL, N_PARAMS), dtype=np.float32)
        self.last_limited_local_gain = np.zeros(batch_size, dtype=np.float32)
        self.diagnostic_samples = []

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
            residual_max = float(RL['HYBRID']['RESIDUAL_MAX'])
            residual = residual_max * torch.tanh(raw)
            jacobian_norm_sq = torch.zeros(len(N), dtype=torch.float32)
            for channel in range(N_PARAMS):
                inputs = (features, previous) if self.use_u_prev else (features,)
                grads = torch.autograd.grad(residual[:, channel].sum(), inputs,
                                            retain_graph=channel + 1 < N_PARAMS,
                                            allow_unused=True)
                if grads[0] is not None:
                    jacobian_norm_sq += grads[0].reshape(len(N), -1).square().sum(dim=1)
                if self.use_u_prev and grads[1] is not None:
                    jacobian_norm_sq += grads[1].square().sum(dim=1)
            local_norm = torch.sqrt(jacobian_norm_sq)
            scale = torch.clamp(self.local_gain_limit / local_norm.clamp_min(1e-12), max=1.0)
            limited_gain = (local_norm * scale).detach().numpy()
            requested = residual.detach().numpy()
            residual_before_amplitude = (residual * scale[:, None]).detach().numpy()
            bounded_residual = np.clip(residual_before_amplitude,
                                       -self.amplitude_limit, self.amplitude_limit)
            correction = self.alpha * bounded_residual
            self.last_limited_local_gain = limited_gain
            if self.collect_diagnostics:
                self.diagnostic_samples.append({
                    'requested': requested.copy(),
                    'after_local_gain': residual_before_amplitude.copy(),
                    'applied': bounded_residual.copy(),
                    'command_correction': correction.copy(),
                    'local_gain_raw': local_norm.detach().numpy().copy(),
                    'local_gain_scale': scale.detach().numpy().copy(),
                })
        return correction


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
    seeds = [seed + episode for episode in range(episodes)]
    noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
    env = PlantBatch(batch_P, D, noise, **sensor_arguments(profile))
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
    # The outer DelayedActuator applies slew after delay; do not constrain it twice.
    return R.PID(values['kp'], values['ki'], values['kd'])


def _gains_dict(pid):
    return {key: np.asarray(getattr(pid, key)).tolist() for key in ('kp', 'ki', 'kd')}


def nominal_rls_reference(params, seed=RLS_REFERENCE_SEED, samples=512, tick=40):
    """Fit baseline per-channel ARX coefficients on a frozen nominal linearization.

    This deterministic identification is done on the shaft model only and is
    never estimated from validation/final episodes or CNN outcomes.
    """
    if samples < 32:
        raise ValueError('RLS reference identification requires at least 32 samples')
    x_star, states = O.nominal_program(params, T_TOTAL, states=True)
    h = O.band(x_star)[0]
    A, Bm, C = O.linearize(params, tick, states[0, tick], h[tick])
    rng = np.random.default_rng(seed)
    state_delta = np.zeros((N_PARAMS, O.N_S), dtype=float)
    previous_output = np.zeros(N_PARAMS, dtype=float)
    design, target = [], []
    for _ in range(samples):
        excitation = rng.choice((-0.15, 0.15), size=N_PARAMS)
        state_delta = state_delta @ A.T + excitation[:, None] * Bm.T
        output = np.einsum('ij,ij->i', C, state_delta)
        design.append(np.column_stack((previous_output, excitation)))
        target.append(output)
        previous_output = output
    design, target = np.stack(design), np.stack(target)
    reference = np.empty((N_PARAMS, 2), dtype=float)
    for channel in range(N_PARAMS):
        reference[channel] = np.linalg.lstsq(design[:, channel, :], target[:, channel], rcond=None)[0]
    if (not np.isfinite(reference).all()
            or np.any(np.abs(reference[:, 1]) <= 1e-12)):
        raise RuntimeError('nominal linearization did not yield finite, identifiable per-channel RLS gains')
    return reference


def _load_base_pid():
    path = os.path.join(ROOT, 'tuned', 'pid_ode.json')
    with open(path, encoding='utf-8') as stream:
        data = json.load(stream)
    return {key: np.asarray(data[key], dtype=float) for key in ('kp', 'ki', 'kd')}, path


def _onset(disturbance):
    active = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
    return int(active[0]) if active.size else T_START


def _controller_set(profile, fixed_pid, retuned_pid, base_params, cnn_actor,
                    adaptive_reference, residual_actor=None):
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
        'pid_shaft_rls_adaptive': RLSAdaptivePID(
            _pid(fixed_pid), adaptive_reference,
            forgetting_factor=RLS_FORGETTING_FACTOR,
            scale_bounds=RLS_GAIN_SCALE_BOUNDS,
            adaptation_deadband=RLS_ADAPTATION_DEADBAND,
            excitation_min=RLS_EXCITATION_MIN,
            initial_covariance=RLS_INITIAL_COVARIANCE),
    }
    if cnn_actor is not None:
        import copy
        policies['cnn_frozen_standalone'] = StandaloneCNN(copy.deepcopy(cnn_actor))
    if residual_actor is not None:
        import copy
        policies['pid_shaft_cnn_residual'] = HybridPID(
            _pid(fixed_pid), CNNResidual(copy.deepcopy(residual_actor)))
    return {name: DelayedActuator(policy, profile['actuator_delay_ticks'],
                                  lag_ticks=profile.get('actuator_lag_ticks', 0.0))
            for name, policy in policies.items()}


def _run_episode(profile, disturbance, seed, controller):
    noise = measurement_noise(profile, [seed], T_TOTAL, N_PARAMS)
    delayed = disturbance
    env = CL.simulate_batch(O.BASE_PRODUCT, delayed, noise, controller, P=profile['P'],
                            **sensor_arguments(profile))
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


def run_benchmark(splits=('train', 'validation', 'development', 'control'),
                  eval_replicates=DEFAULT_EVALUATION_REPLICATES,
                  calibration_episodes=1000, pid_candidates=128,
                  weights_path=None, calibration_seed=CALIBRATION_SEED,
                  design_seed=DESIGN_SEED, evaluation_seed=EVALUATION_SEED,
                  selected_scenarios=SCENARIOS, residual_actor=None,
                  allow_final=False, allow_control=False,
                  pid_design_seed=PID_RETUNE_DESIGN_SEED):
    """Run paired, report-only profile/scenario evaluations; never trains a CNN."""
    if not eval_replicates or eval_replicates < 1 or pid_candidates < 1:
        raise ValueError('replicates and PID candidates must be positive')
    if any(split not in SPLITS for split in splits) or not splits:
        raise ValueError(f'splits must be a non-empty subset of {SPLITS}')
    if 'final' in splits and not allow_final:
        raise ValueError('final holdout is locked; explicit author authorization is required')
    if 'final' in splits and residual_actor is None:
        raise ValueError('final holdout requires the frozen, provenance-tracked residual actor')
    if 'control' in splits and (weights_path or residual_actor is not None) and not allow_control:
        raise ValueError('control outcome set is locked for checkpoint evaluation until explicit author authorization')
    if any(name not in SCENARIOS for name in selected_scenarios):
        raise ValueError(f'scenarios must be selected from {SCENARIOS}')

    registry = stage4_profile_registry()
    profiles = [(split, item) for split in splits for item in registry[split].values()]
    fixed_pid, fixed_pid_path = _load_base_pid()
    base_params = O.product_params(O.BASE_PRODUCT, 1)
    adaptive_reference = nominal_rls_reference(base_params)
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
        design_pid_seed = int(pid_design_seed + profile_index)
        retuned_pid = R.tune_pid_for_params(
            P, n_cand=pid_candidates, seed=design_pid_seed,
            actuator_delay=profile['actuator_delay_ticks'],
            actuator_lag_ticks=profile.get('actuator_lag_ticks', 0.0),
            sensor_bias=(profile.get('sensor_model') or {}).get('bias'),
            sensor_quantization=(profile.get('sensor_model') or {}).get('quantization_step'),
            noise_rho=(profile.get('sensor_model') or {}).get('colored_noise_rho', 0.0))
        profile_setups[profile_key] = {
            'split': split, 'profile_sha256': profile_fingerprint(profile),
            'actuator_delay_ticks': int(profile['actuator_delay_ticks']),
            'actuator_lag_ticks': float(profile.get('actuator_lag_ticks', 0.0)),
            'sensor_model': profile.get('sensor_model'),
            'control_screening_required': bool(profile.get('control_screening_required', False)),
            'validation_role': profile.get('validation_role'),
            'fixed_pid_source': os.path.relpath(fixed_pid_path, ROOT),
            'retuned_pid_design_seed': design_pid_seed,
            'retuned_pid_candidates': int(pid_candidates),
            'retuned_pid_gains': _gains_dict(retuned_pid),
            'rls_reference_arx': adaptive_reference.tolist(),
            'rls_configuration': {
                'forgetting_factor': RLS_FORGETTING_FACTOR,
                'gain_scale_bounds': list(RLS_GAIN_SCALE_BOUNDS),
                'adaptation_deadband': RLS_ADAPTATION_DEADBAND,
                'excitation_min': RLS_EXCITATION_MIN,
                'initial_covariance': RLS_INITIAL_COVARIANCE,
                'reference_model': 'frozen tick-40 linearization of base shaft; deterministic PRBS identification',
            },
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
        controllers = _controller_set(profile, fixed_pid, retuned_pid, base_params,
                                      cnn_ac, adaptive_reference, residual_actor)
        # All seven requested systems are required for a comparison; without a
        # compatible actor, leave CNN rows explicitly missing rather than faking them.
        for scenario in selected_scenarios:
            disturbance = Sc.scenario(scenario)
            for replicate in range(eval_replicates):
                seed = _seed(evaluation_seed, profile_index, scenario, replicate)
                for policy_name in POLICY_NAMES:
                    if policy_name not in controllers:
                        records.append({
                            'split': split, 'profile': name, 'profile_sha256': profile_setups[profile_key]['profile_sha256'],
                            'control_screening_required': profile_setups[profile_key]['control_screening_required'],
                            'validation_role': profile_setups[profile_key]['validation_role'],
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
                        'control_screening_required': profile_setups[profile_key]['control_screening_required'],
                        'validation_role': profile_setups[profile_key]['validation_role'],
                        'scenario': scenario, 'replicate': replicate, 'seed': seed,
                        'controller': policy_name, 'status': 'evaluated', **result,
                    }
                    records.append(record)
    aggregates = aggregate_records(records)
    return {
        'study': 'Stage 4 report-only transfer benchmark with RLS-adaptive PID and bounded CNN residual',
        'protocol_version': 3,
        'splits': list(splits), 'scenarios': list(selected_scenarios),
        'evaluation_replicates': int(eval_replicates),
        'paired_inference': {
            'target_replicates': DEFAULT_EVALUATION_REPLICATES,
            'minimum_for_planned_inference': MIN_INFERENCE_REPLICATES,
            'minimum_independent_profile_clusters': MIN_PROFILE_CLUSTERS,
            'actual_sample_adequate': bool(eval_replicates >= MIN_INFERENCE_REPLICATES),
            'confidence_level': 0.95,
            'descriptive_interval': 'two-sided paired Student-t interval per profile; not a cluster-level confirmatory interval',
            'confirmatory_interval': 'two-level paired percentile bootstrap resampling profiles, then seeds within profile',
            'bootstrap_resamples': 2000,
            'noninferiority_margins_author_locked': {'IAE_ratio': 1.05, 'FA_difference': 0.01,
                                                     'static_difference_N': 0.005},
            'noninferiority_status': 'AUTHOR_PREREGISTERED_SUPERVISOR_CONFIRMATION_PENDING',
        },
        'seed_blocks': {'spc_calibration': int(calibration_seed), 'ewma_design': int(design_seed),
                        'pid_retune_design': int(pid_design_seed),
                        'evaluation': int(evaluation_seed), 'rls_reference': RLS_REFERENCE_SEED,
                        'blocks_are_disjoint': True},
        'controllers': list(POLICY_NAMES),
        'controller_definitions': {
            'pid_shaft_fixed': 'base-product PID gains from tuned/pid_ode.json, no profile retuning',
            'pid_profile_retuned': 'profile-matched PID tuned on separate deterministic design seed; not CNN training data',
            'mpc_shaft_fixed': 'MPC model/nominal recipe from shaft applied to evaluation profile',
            'mpc_profile_retuned': 'MPC model from the exact profile parameters',
            'pid_shaft_rls_adaptive': 'shaft PID with per-channel online RLS ARX input-gain estimation and bounded gain scaling; no neural network',
            'cnn_frozen_standalone': 'deterministic actor from supplied checkpoint; zero-shot, no fine-tuning',
            'pid_shaft_cnn_residual': 'shaft PID plus separately supplied, residual-trained CNN; standalone checkpoint is never reused as residual initialization',
        },
        'rls_adaptive_pid': {
            'forgetting_factor': RLS_FORGETTING_FACTOR,
            'gain_scale_bounds': list(RLS_GAIN_SCALE_BOUNDS),
            'adaptation_deadband': RLS_ADAPTATION_DEADBAND,
            'excitation_min': RLS_EXCITATION_MIN,
            'initial_covariance': RLS_INITIAL_COVARIANCE,
            'reference_model': 'base-shaft tick-40 frozen linearization, identified with deterministic independent PRBS',
            'status': 'development-only frozen comparator; selected before CNN training; not an acceptance result',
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
            'status': 'AUTHOR_PREREGISTERED_BEFORE_TRAINING; SUPERVISOR_CONFIRMATION_PENDING',
            'values': {'IAE_ratio_upper': 1.05, 'FA_difference_upper': 0.01,
                       'tail_static_difference_upper_N': 0.005},
            'comparators': 'fixed shaft PID is H1 baseline; retuned PID and MPC are performance references',
            'inference': 'one-sided 95% two-level paired bootstrap; classify each margin as noninferior, inferior, or inconclusive',
        },
        'holdout_access': {
            'final_requested': 'final' in splits,
            'final_opening_authorized': bool(allow_final and residual_actor is not None),
            'control_requested': 'control' in splits,
            'control_opening_authorized': bool(allow_control and residual_actor is not None),
            'final_requires_frozen_actor': True,
            'previously_viewed_stress_profiles_split': 'development',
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
        'clustered_paired_comparisons': clustered_paired_comparisons(records),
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
    """Per-profile descriptive paired deltas; confirmatory inference is clustered below."""
    grouped = {}
    for row in records:
        if row.get('status') != 'evaluated':
            continue
        group_key = (row['split'], row['profile'], row['profile_sha256'], row['scenario'])
        pair_key = (row['replicate'], row['seed'])
        grouped.setdefault(group_key, {}).setdefault(pair_key, {})[row['controller']] = row

    result = []
    for candidate in PAIRED_CANDIDATES:
        for group_key, pairs in grouped.items():
            if not any(candidate in controllers for controllers in pairs.values()):
                continue
            deltas = {metric: [] for metric in PAIRED_METRICS}
            paired_n = 0
            fixed_iae, compared_iae, retuned_iae = [], [], []
            for controllers in pairs.values():
                fixed = controllers.get('pid_shaft_fixed')
                comparison = controllers.get(candidate)
                retuned = controllers.get('pid_profile_retuned')
                if fixed is None or comparison is None:
                    continue
                paired_n += 1
                for metric in PAIRED_METRICS:
                    deltas[metric].append(float(comparison[metric]) - float(fixed[metric]))
                fixed_iae.append(float(fixed['IAE']))
                compared_iae.append(float(comparison['IAE']))
                if retuned is not None:
                    retuned_iae.append(float(retuned['IAE']))
                else:
                    retuned_iae.append(np.nan)

            difference_stats = {metric: _mean_t_interval(values) for metric, values in deltas.items() if values}
            control = group_key[0] == 'control'
            noninferiority = {
                'status': 'DESCRIPTIVE_ONLY_USE_CLUSTERED_BOOTSTRAP_FOR_H1',
                'author_margins': {'IAE_ratio': 1.05, 'FA_difference': 0.01, 'static_difference': 0.005},
                'supervisor_confirmation': 'PENDING',
            } if control and candidate == 'pid_shaft_cnn_residual' else None
            fixed_mean = float(np.mean(fixed_iae)) if fixed_iae else None
            compared_mean = float(np.mean(compared_iae)) if compared_iae else None
            retuned_values = np.asarray(retuned_iae, dtype=float)
            has_retuned = bool(paired_n and retuned_values.size == paired_n
                                and np.isfinite(retuned_values).all())
            retuned_mean = float(retuned_values.mean()) if has_retuned else None
            baseline_gap = fixed_mean - retuned_mean if has_retuned and fixed_mean is not None else None
            baseline_eligible = bool(has_retuned and fixed_mean > 0.0
                                     and baseline_gap >= 0.10 * fixed_mean)
            gap_estimate = (((fixed_mean - compared_mean) / baseline_gap)
                            if baseline_eligible and baseline_gap > 1e-12 else None)
            gap_summary = {
                'estimate': gap_estimate,
                'ci95': [None, None],
                'paired_seed_bootstrap_ci95_descriptive': [None, None],
                'formula': f'(IAE_fixed_shaft_PID - IAE_{candidate}) / (IAE_fixed_shaft_PID - IAE_retuned_PID)',
                'fixed_pid_mean': fixed_mean, 'candidate_mean': compared_mean,
                'retuned_pid_mean': retuned_mean, 'baseline_gap': baseline_gap,
                'eligible_baseline_gap_profile': baseline_eligible,
                'status': ('DESCRIPTIVE_ESTIMATE_CLUSTER_CI_REQUIRED' if gap_estimate is not None
                           else 'UNDEFINED_BASELINE_GAP_BELOW_10_PERCENT'),
            }
            row = {
                'split': group_key[0], 'profile': group_key[1], 'profile_sha256': group_key[2],
                'scenario': group_key[3], 'candidate_controller': candidate,
                'paired_replicates': paired_n,
                'inference_sample_adequate': bool(paired_n >= MIN_INFERENCE_REPLICATES),
                'paired_differences_candidate_minus_fixed_pid': difference_stats,
                'control_noninferiority': noninferiority,
                'gap_closure_candidate_vs_retuned_pid': gap_summary,
            }
            if candidate == 'pid_shaft_cnn_residual':
                row['paired_differences_hybrid_minus_fixed_pid'] = difference_stats
                row['gap_closure_hybrid_vs_retuned_pid'] = gap_summary
            result.append(row)
    return result


def clustered_paired_comparisons(records, bootstrap_replicates=2000, seed=8_500_000):
    """Two-level paired bootstrap: profile clusters, then replicates within each profile."""
    if bootstrap_replicates < 200:
        raise ValueError('cluster bootstrap requires at least 200 resamples')
    grouped = {}
    for row in records:
        if row.get('status') != 'evaluated':
            continue
        profile_key = (row['split'], row['profile'], row['profile_sha256'], row['scenario'])
        pair_key = (row['replicate'], row['seed'])
        grouped.setdefault(profile_key, {}).setdefault(pair_key, {})[row['controller']] = row

    by_comparison = {}
    for profile_key, pairs in grouped.items():
        for candidate in PAIRED_CANDIDATES:
            matched = []
            for controllers in pairs.values():
                fixed, compared = controllers.get('pid_shaft_fixed'), controllers.get(candidate)
                retuned = controllers.get('pid_profile_retuned')
                if fixed is not None and compared is not None:
                    control_case = bool(fixed.get('control_case_eligible'))
                    control_profile = bool(fixed.get('control_profile_selected'))
                    if fixed.get('control_screening_required'):
                        if profile_key[3] in ('S1', 'S3') and not control_case:
                            continue
                        if profile_key[3] not in ('S1', 'S3') and not control_profile:
                            continue
                    matched.append((fixed, compared, retuned))
            if matched:
                fixed = matched[0][0]
                scope = ('control_outcome' if profile_key[0] == 'control' else
                         'validation_control' if fixed.get('control_screening_required') else 'standard')
                key = (profile_key[0], profile_key[3], candidate, scope)
                by_comparison.setdefault(key, []).append((profile_key, matched))

    rng = np.random.default_rng(seed)
    summaries = []
    for (split, scenario, candidate, scope), clusters in sorted(by_comparison.items()):
        profile_data = []
        for profile_key, matched in clusters:
            fixed = np.asarray([pair[0]['IAE'] for pair in matched], dtype=float)
            compared = np.asarray([pair[1]['IAE'] for pair in matched], dtype=float)
            retuned = np.asarray([pair[2]['IAE'] if pair[2] is not None else np.nan for pair in matched], dtype=float)
            differences = {
                metric: np.asarray([float(pair[1][metric]) - float(pair[0][metric]) for pair in matched])
                for metric in PAIRED_METRICS
            }
            profile_data.append({'key': profile_key, 'fixed': fixed, 'compared': compared,
                                 'retuned': retuned, 'differences': differences,
                                 'paired_replicates': len(fixed),
                                 'control_screening_required': bool(matched[0][0].get('control_screening_required'))})

        def summarize(values):
            values = np.asarray(values, dtype=float)
            return {'estimate': float(np.mean(values)),
                    'ci95': [float(v) for v in np.quantile(values, (0.025, 0.975))],
                    'one_sided_95': {'lower': float(np.quantile(values, 0.05)),
                                     'upper': float(np.quantile(values, 0.95))}}

        point_differences = {
            metric: float(np.mean([cluster['differences'][metric].mean() for cluster in profile_data]))
            for metric in PAIRED_METRICS
        }
        eligible = []
        for cluster in profile_data:
            if not np.isfinite(cluster['retuned']).all():
                continue
            paired_gap = cluster['fixed'] - cluster['retuned']
            if cluster['fixed'].mean() <= 0.0 or paired_gap.mean() < 0.10 * cluster['fixed'].mean():
                continue
            profile_rng = np.random.default_rng(seed + len(eligible) + sum(ord(c) for c in cluster['key'][1]))
            indices = profile_rng.integers(0, len(paired_gap), size=(bootstrap_replicates, len(paired_gap)))
            gap_lower = float(np.quantile(paired_gap[indices].mean(axis=1), 0.05))
            if gap_lower > 0.0:
                eligible.append(cluster)
        point_ratio = (float(np.mean([cluster['compared'].mean() for cluster in profile_data])
                             / np.mean([cluster['fixed'].mean() for cluster in profile_data])))
        if eligible:
            gap_fixed = float(np.mean([cluster['fixed'].mean() for cluster in eligible]))
            gap_compared = float(np.mean([cluster['compared'].mean() for cluster in eligible]))
            gap_retuned = float(np.mean([cluster['retuned'].mean() for cluster in eligible]))
            point_gap = ((gap_fixed - gap_compared) / (gap_fixed - gap_retuned)
                         if gap_fixed - gap_retuned > 1e-12 else None)
        else:
            gap_fixed = gap_compared = gap_retuned = point_gap = None

        boot_differences = {metric: [] for metric in PAIRED_METRICS}
        boot_log_ratios, boot_gaps = [], []
        for _ in range(bootstrap_replicates):
            selected = rng.integers(0, len(profile_data), size=len(profile_data))
            sampled_profile_means = {metric: [] for metric in PAIRED_METRICS}
            sampled_fixed, sampled_compared = [], []
            for profile_index in selected:
                cluster = profile_data[int(profile_index)]
                n = len(cluster['fixed'])
                replicate_indices = rng.integers(0, n, size=n)
                for metric in PAIRED_METRICS:
                    sampled_profile_means[metric].append(
                        float(cluster['differences'][metric][replicate_indices].mean()))
                sampled_fixed.append(float(cluster['fixed'][replicate_indices].mean()))
                sampled_compared.append(float(cluster['compared'][replicate_indices].mean()))
            for metric in PAIRED_METRICS:
                boot_differences[metric].append(float(np.mean(sampled_profile_means[metric])))
            boot_log_ratios.append(float(np.log(np.mean(sampled_compared) / np.mean(sampled_fixed))))
            if eligible:
                selected_eligible = rng.integers(0, len(eligible), size=len(eligible))
                gap_fixed_sample, gap_compared_sample, gap_retuned_sample = [], [], []
                for profile_index in selected_eligible:
                    cluster = eligible[int(profile_index)]
                    n = len(cluster['fixed'])
                    replicate_indices = rng.integers(0, n, size=n)
                    gap_fixed_sample.append(float(cluster['fixed'][replicate_indices].mean()))
                    gap_compared_sample.append(float(cluster['compared'][replicate_indices].mean()))
                    gap_retuned_sample.append(float(cluster['retuned'][replicate_indices].mean()))
                denominator = float(np.mean(gap_fixed_sample) - np.mean(gap_retuned_sample))
                if denominator > 1e-12:
                    boot_gaps.append(float((np.mean(gap_fixed_sample) - np.mean(gap_compared_sample)) / denominator))

        difference_stats = {metric: {'estimate': point_differences[metric],
                                     'ci95': summarize(boot_differences[metric])['ci95'],
                                     'one_sided_95': summarize(boot_differences[metric])['one_sided_95']}
                            for metric in PAIRED_METRICS}
        log_ratio_summary = summarize(boot_log_ratios)
        ratio_ci = [float(np.exp(value)) for value in log_ratio_summary['ci95']]
        ratio_one_sided = {'lower': float(np.exp(log_ratio_summary['one_sided_95']['lower'])),
                           'upper': float(np.exp(log_ratio_summary['one_sided_95']['upper']))}
        gap_ci = summarize(boot_gaps)['ci95'] if boot_gaps else [None, None]
        gap_one_sided = (summarize(boot_gaps)['one_sided_95'] if boot_gaps else
                         {'lower': None, 'upper': None})
        adequate = bool(len(profile_data) >= MIN_PROFILE_CLUSTERS
                        and all(cluster['paired_replicates'] >= MIN_INFERENCE_REPLICATES
                                for cluster in profile_data))
        noninferiority = None
        if scope in ('control_outcome', 'validation_control') and candidate == 'pid_shaft_cnn_residual':
            margins = {'IAE_ratio': 1.05, 'FA_difference': 0.01, 'static_difference': 0.005}
            applicable_margins = (margins if scenario in ('S1', 'S3')
                                  else {'FA_difference': margins['FA_difference']})
            if not adequate:
                decisions = {name: 'INCONCLUSIVE_INSUFFICIENT_CLUSTERS_OR_SEEDS' for name in margins}
            else:
                bounds = {'IAE_ratio': ratio_one_sided,
                          'FA_difference': difference_stats['FA']['one_sided_95'],
                          'static_difference': difference_stats['static']['one_sided_95']}
                decisions = {name: 'NOT_APPLICABLE_S4' for name in margins
                             if scenario == 'S4' and name != 'FA_difference'}
                for name, margin in applicable_margins.items():
                    lower, upper = bounds[name]['lower'], bounds[name]['upper']
                    if upper <= margin:
                        decisions[name] = 'NONINFERIOR'
                    elif lower > margin:
                        decisions[name] = 'INFERIOR'
                    else:
                        decisions[name] = 'INCONCLUSIVE'
            applied_decisions = [decisions[name] for name in applicable_margins]
            status = ('NONINFERIOR' if all(value == 'NONINFERIOR' for value in applied_decisions) else
                      'INFERIOR' if any(value == 'INFERIOR' for value in applied_decisions) else
                      'INCONCLUSIVE')
            noninferiority = {'status': status, 'metrics': decisions, 'margins': margins,
                              'scope': scope, 'scenario': scenario,
                              'applicable_metrics': list(applicable_margins),
                              'confirmation_status': 'AUTHOR_PREREGISTERED_SUPERVISOR_CONFIRMATION_PENDING'}
        summaries.append({
            'split': split, 'scope': scope, 'scenario': scenario, 'candidate_controller': candidate,
            'profile_clusters': len(profile_data),
            'paired_replicates_total': int(sum(len(cluster['fixed']) for cluster in profile_data)),
            'cluster_inference_adequate': adequate,
            'bootstrap_replicates': int(bootstrap_replicates),
            'method': 'two-level paired percentile bootstrap: resample profile clusters, then seeds within profile',
            'paired_differences_candidate_minus_fixed_pid': difference_stats,
            'IAE_ratio_candidate_over_fixed_pid': {
                'estimate': point_ratio, 'ci95': ratio_ci,
                'one_sided_95': ratio_one_sided,
                'point_estimate': 'ratio of equal-profile-weighted mean IAE; CI bootstraps its logarithm',
            },
            'gap_closure_candidate_vs_retuned_pid': {
                'estimate': point_gap, 'ci95': gap_ci, 'one_sided_95': gap_one_sided,
                'formula': '(mean IAE_fixed - mean IAE_candidate) / (mean IAE_fixed - mean IAE_retuned)',
                'baseline_eligible_profiles': len(eligible),
                'eligibility': 'PID-only gap >= 10% of fixed PID IAE and within-profile paired seed-bootstrap lower 95% bound > 0',
                'status': 'ESTIMATED' if point_gap is not None and boot_gaps else 'UNDEFINED_NO_ELIGIBLE_BASELINE_GAP',
            },
            'control_noninferiority': noninferiority,
        })
    return summaries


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
        columns = ('split', 'profile', 'profile_sha256', 'scenario', 'candidate_controller', 'paired_replicates',
                   'inference_sample_adequate', 'metric', 'paired_difference_mean', 'paired_difference_sd',
                   'paired_difference_ci95_low', 'paired_difference_ci95_high', 'noninferiority_margin',
                   'noninferiority_status', 'gap_closure_mean', 'gap_closure_ci95_low', 'gap_closure_ci95_high',
                   'gap_closure_eligible_pairs')
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for comparison in report.get('paired_comparisons', []):
            gap = comparison['gap_closure_candidate_vs_retuned_pid']
            for metric, stats in comparison['paired_differences_candidate_minus_fixed_pid'].items():
                ni = (comparison.get('control_noninferiority') or {}).get(metric, {})
                writer.writerow({
                    'split': comparison['split'], 'profile': comparison['profile'],
                    'profile_sha256': comparison['profile_sha256'], 'scenario': comparison['scenario'],
                    'candidate_controller': comparison['candidate_controller'],
                    'paired_replicates': comparison['paired_replicates'],
                    'inference_sample_adequate': comparison['inference_sample_adequate'], 'metric': metric,
                    'paired_difference_mean': stats['mean'], 'paired_difference_sd': stats['sd'],
                    'paired_difference_ci95_low': stats['ci95'][0], 'paired_difference_ci95_high': stats['ci95'][1],
                    'noninferiority_margin': ni.get('margin'), 'noninferiority_status': ni.get('status'),
                    'gap_closure_mean': gap['mean'], 'gap_closure_ci95_low': gap['ci95'][0],
                    'gap_closure_ci95_high': gap['ci95'][1],
                    'gap_closure_eligible_pairs': gap['eligible_positive_baseline_gap_pairs'],
                })
    clustered_path = os.path.splitext(csv_path)[0] + '_clustered_paired.csv'
    with open(clustered_path, 'w', encoding='utf-8-sig', newline='') as stream:
        columns = ('split', 'scenario', 'candidate_controller', 'profile_clusters',
                   'paired_replicates_total', 'cluster_inference_adequate', 'metric',
                   'estimate', 'ci95_low', 'ci95_high', 'iae_ratio_estimate',
                   'iae_ratio_ci95_low', 'iae_ratio_ci95_high', 'gap_closure_estimate',
                   'gap_closure_ci95_low', 'gap_closure_ci95_high')
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for comparison in report.get('clustered_paired_comparisons', []):
            ratio = comparison['IAE_ratio_candidate_over_fixed_pid']
            gap = comparison['gap_closure_candidate_vs_retuned_pid']
            for metric, stats in comparison['paired_differences_candidate_minus_fixed_pid'].items():
                writer.writerow({
                    'split': comparison['split'], 'scenario': comparison['scenario'],
                    'candidate_controller': comparison['candidate_controller'],
                    'profile_clusters': comparison['profile_clusters'],
                    'paired_replicates_total': comparison['paired_replicates_total'],
                    'cluster_inference_adequate': comparison['cluster_inference_adequate'],
                    'metric': metric, 'estimate': stats['estimate'],
                    'ci95_low': stats['ci95'][0], 'ci95_high': stats['ci95'][1],
                    'iae_ratio_estimate': ratio['estimate'],
                    'iae_ratio_ci95_low': ratio['ci95'][0], 'iae_ratio_ci95_high': ratio['ci95'][1],
                    'gap_closure_estimate': gap['estimate'],
                    'gap_closure_ci95_low': gap['ci95'][0], 'gap_closure_ci95_high': gap['ci95'][1],
                })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    safe_default_splits = ('train', 'validation', 'development', 'control')
    parser.add_argument('--splits', default=','.join(safe_default_splits))
    parser.add_argument('--scenarios', default=','.join(SCENARIOS))
    parser.add_argument('--replicates', type=int, default=DEFAULT_EVALUATION_REPLICATES,
                        help='paired evaluation seeds per profile/scenario (default 40; smaller values are smoke tests only)')
    parser.add_argument('--calibration-episodes', type=int, default=1000)
    parser.add_argument('--pid-candidates', type=int, default=128)
    parser.add_argument('--weights', default=None,
                        help='compatible frozen CNN checkpoint; omit to record CNN rows as skipped')
    parser.add_argument('--allow-final', action='store_true',
                        help='unlock final holdout only with a frozen residual actor supplied through the Python API')
    parser.add_argument('--output-json', default=DEFAULT_JSON)
    parser.add_argument('--output-csv', default=DEFAULT_CSV)
    parser.add_argument('--seed-calibration', type=int, default=CALIBRATION_SEED)
    parser.add_argument('--seed-design', type=int, default=DESIGN_SEED)
    parser.add_argument('--seed-pid-design', type=int, default=PID_RETUNE_DESIGN_SEED)
    parser.add_argument('--seed-evaluation', type=int, default=EVALUATION_SEED)
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(
            splits=tuple(value.strip() for value in args.splits.split(',') if value.strip()),
            selected_scenarios=tuple(value.strip() for value in args.scenarios.split(',') if value.strip()),
            eval_replicates=args.replicates, calibration_episodes=args.calibration_episodes,
            pid_candidates=args.pid_candidates, weights_path=args.weights,
            calibration_seed=args.seed_calibration, design_seed=args.seed_design,
            evaluation_seed=args.seed_evaluation, allow_final=args.allow_final,
            pid_design_seed=args.seed_pid_design)
        write_report(report, args.output_json, args.output_csv)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        parser.error(str(error))
    evaluated = sum(row['status'] == 'evaluated' for row in report['records'])
    skipped = sum(row['status'].startswith('SKIPPED_') for row in report['records'])
    print(f"Records: {len(report['records'])}; evaluated={evaluated}; skipped CNN rows={skipped}")
    print(f"JSON: {os.path.abspath(args.output_json)}")
    print(f"CSV: {os.path.abspath(args.output_csv)}")
    print(f"Paired comparison CSV: {os.path.abspath(os.path.splitext(args.output_csv)[0] + '_paired.csv')}")
    print(f"Clustered paired CSV: {os.path.abspath(os.path.splitext(args.output_csv)[0] + '_clustered_paired.csv')}")
    print('No CNN training, checkpoint selection, production checkpoint modification, or threshold changes were performed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
