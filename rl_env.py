"""RL episode generation and batched physical environments backed by plant_batch."""

import numpy as np
import torch

import ode_scenarios as Sc
import plant_equations as O
from config import G, N_PARAMS, T_START, T_TOTAL, WINDOW
from config_rl import RL
from plant_batch import S_MIN, PlantBatch

TRAIN_PRODUCTS = [p for p in O.PRODUCTS if p != O.NEW_PRODUCT]
N_STEPS = T_TOTAL - 1
PRIV_DIM = 16


def _dt(dev):
    return torch.float64 if dev.type == 'cpu' else torch.float32


def _simulate_response_mask(P, D, threshold=0.01):
    """Measure channels that respond to each episode's disturbance with zero control."""
    B, T = D.shape[:2]
    if not np.any(D):
        return np.zeros((B, N_PARAMS), dtype=bool)

    env = PlantBatch(P, D, np.zeros_like(D))
    zero_u = np.zeros((B, N_PARAMS))
    for _ in range(T - 1):
        env.step(zero_u)

    disturbed = np.any(np.abs(D) > 0.0, axis=2)
    t0 = np.where(disturbed.any(axis=1), disturbed.argmax(axis=1), T_START)
    after_t0 = np.arange(T)[None, :, None] >= t0[:, None, None]
    response = np.max(np.where(after_t0, np.abs(env.Y_TRUE), 0.0), axis=1)
    return response > float(threshold)


_INPUT_RESPONSE_MAP = None


def _input_response_map():
    """Cached conservative input-to-output activity map over supported products."""
    global _INPUT_RESPONSE_MAP
    if _INPUT_RESPONSE_MAP is None:
        products = list(O.PRODUCTS)
        names = [name for name in products for _ in range(N_PARAMS)]
        params = [O.product_params(name, 1) for name in names]
        P = {key: np.concatenate([item[key] for item in params]) for key in params[0]}
        D = np.zeros((len(names), T_TOTAL, N_PARAMS))
        for row in range(len(names)):
            channel = row % N_PARAMS
            D[row, T_START:, channel] = Sc.AMP_NOM[channel]
        masks = _simulate_response_mask(P, D, threshold=0.003)
        _INPUT_RESPONSE_MAP = masks.reshape(len(products), N_PARAMS, N_PARAMS).any(axis=0)
        _INPUT_RESPONSE_MAP |= np.eye(N_PARAMS, dtype=bool)
    return _INPUT_RESPONSE_MAP


def _physical_response_mask(D):
    """Conservatively map disturbed input channels to physically coupled outputs."""
    active_inputs = np.any(np.abs(D) > 0.0, axis=1)
    return np.any(active_inputs[:, :, None] & _input_response_map()[None, :, :], axis=1)


def make_params(rng, B, strength, products=None, mult=None):
    names = products or TRAIN_PRODUCTS
    idx = rng.randint(0, len(names), B)
    base = [O.product_params(n, 1) for n in names]
    params = {k: np.stack([base[i][k][0] for i in idx]) for k in base[0]}
    if strength > 0:
        params = O.randomize(params, rng, strength, ranges=RL['DR'].get('RANGES'))
    for key, factor in (mult or {}).items():
        params[key] = params[key] * factor
    return params


def _episode(P, D, act, noise, ns, names, responses_verified=False):
    nz = np.abs(D).max(axis=2) > 0
    quiet = ~nz.any(axis=1)
    act = np.asarray(act, dtype=bool)
    if not responses_verified:
        act = act | _physical_response_mask(D)
    return {'P': P, 'D': D, 'noise': noise, 'ns': np.asarray(ns, dtype=float),
            'act': act, 't0': np.where(quiet, T_START, nz.argmax(axis=1)),
            'quiet': quiet, 'names': list(names)}


def _cat_eps(a, b):
    out = {'P': {k: np.concatenate([a['P'][k], b['P'][k]]) for k in a['P']}}
    for key in ('D', 'noise', 'ns', 'act', 't0', 'quiet'):
        out[key] = np.concatenate([a[key], b[key]])
    out['names'] = list(a['names']) + list(b['names'])
    return out


def sample_episodes(rng, n, noise_range=None, strength=None):
    dr = RL['DR']
    lo, hi = noise_range or dr['NOISE']
    P = make_params(rng, n, dr['STRENGTH'] if strength is None else strength)
    D, act = Sc.sample(rng, n)
    return _episode(P, D, act, rng.standard_normal((n, T_TOTAL, N_PARAMS)),
                    rng.uniform(lo, hi, n), ['dr'] * n)


_ACCEPTANCE_RESPONSES = None


def _acceptance_response_masks():
    """Physical output channels that respond in the fixed acceptance scenarios."""
    global _ACCEPTANCE_RESPONSES
    if _ACCEPTANCE_RESPONSES is None:
        masks = {}
        zero_u = np.zeros((1, N_PARAMS))
        for name in ('S1', 'S2', 'S3', 'S4'):
            disturbance = Sc.scenario(name)
            env = PlantBatch(O.product_params(O.BASE_PRODUCT, 1), disturbance,
                             np.zeros_like(disturbance))
            for _ in range(T_TOTAL - 1):
                env.step(zero_u)
            active_ticks = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
            t0 = int(active_ticks[0]) if active_ticks.size else T_START
            masks[name] = np.max(np.abs(env.Y_TRUE[0, t0:]), axis=0) > 0.01
        _ACCEPTANCE_RESPONSES = masks
    return _ACCEPTANCE_RESPONSES


def sample_training_episodes(rng, n, strength=None):
    """Mix exact S1-S4 acceptance cases with domain-randomized training cases.

    Acceptance ``act`` masks include every output that physically responds, not
    only the input channel where the disturbance was injected. This prevents
    the false-alarm reward from discouraging legitimate cross-channel correction.
    """
    n = int(n)
    if n <= 0:
        raise ValueError('n must be positive')
    fraction = float(RL['PPO'].get('ACCEPTANCE_FRACTION', 0.5))
    if not 0.0 <= fraction <= 1.0:
        raise ValueError('ACCEPTANCE_FRACTION must be in [0, 1]')
    n_accept = min(n, int(round(n * fraction)))
    if fraction > 0.0:
        n_accept = max(1, n_accept)
    if n_accept == 0:
        return sample_episodes(rng, n, strength=strength)
    scenario_names = np.resize(np.array(('S1', 'S2', 'S3', 'S4'), dtype=object), n_accept)
    rng.shuffle(scenario_names)
    disturbances = np.stack([Sc.scenario(name)[0] for name in scenario_names])
    responses = _acceptance_response_masks()
    active = np.stack([responses[name] for name in scenario_names])
    P = make_params(rng, n_accept, RL['DR']['STRENGTH'] if strength is None else strength)
    acceptance = _episode(
        P, disturbances, active,
        rng.standard_normal((n_accept, T_TOTAL, N_PARAMS)), np.ones(n_accept),
        scenario_names.tolist(),
    )
    n_random = int(n) - n_accept
    if not n_random:
        return acceptance
    return _cat_eps(acceptance, sample_episodes(rng, n_random, strength=strength))


def suite_nominal():
    seed0, nq = RL['SEEDS']['NOMINAL'], RL['SEARCH']['N_QUIET']
    Ds, act, names = [], [], []
    for ch in range(N_PARAMS):
        for kind in ('ramp', 'step'):
            sign = 1.0 if (ch + (kind == 'step')) % 2 == 0 else -1.0
            Ds.append(Sc.single(ch, kind, sign * Sc.AMP_NOM[ch], T_START,
                                ramp_len=60)[0])
            mask = np.zeros(N_PARAMS, dtype=bool)
            mask[ch] = True
            act.append(mask)
            names.append(f'{kind} x{ch + 1}')
    for _ in range(nq):
        Ds.append(np.zeros((T_TOTAL, N_PARAMS)))
        act.append(np.zeros(N_PARAMS, dtype=bool))
        names.append('S4')
    n = len(Ds)
    noise = np.stack([np.random.RandomState(seed0 + k).standard_normal((T_TOTAL, N_PARAMS))
                      for k in range(n)])
    return _episode(O.product_params(O.BASE_PRODUCT, n), np.stack(Ds), np.stack(act),
                    noise, np.ones(n), names)


def suite_dr(n=None, seed=None):
    return sample_episodes(np.random.RandomState(seed or RL['SEEDS']['EVAL']),
                           n or RL['SEARCH']['N_EVAL_DR'])


def suite_val():
    dr = sample_episodes(np.random.RandomState(RL['SEEDS']['EVAL']),
                         RL['SEARCH']['N_EVAL_DR'], noise_range=(0.5, 1.5))
    return _cat_eps(suite_nominal(), dr)


def suite_ood():
    rng = np.random.RandomState(RL['SEEDS']['OOD'])
    parts = []
    for spec in RL['OOD']:
        n = RL['SEARCH']['N_OOD_EP']
        P = make_params(rng, n, 0.0, [spec.get('product', O.BASE_PRODUCT)], spec.get('mult'))
        kept_d, kept_act = [], []
        while sum(len(part) for part in kept_d) < n:
            D, act = Sc.sample(rng, 6 * n)
            keep = np.where(np.abs(D).max(axis=(1, 2)) > 0)[0]
            needed = n - sum(len(part) for part in kept_d)
            kept_d.append(D[keep[:needed]])
            kept_act.append(act[keep[:needed]])
        D, act = np.concatenate(kept_d), np.concatenate(kept_act)
        parts.append(_episode(P, D, act,
                              rng.standard_normal((n, T_TOTAL, N_PARAMS)),
                              np.full(n, float(spec.get('ns', 1.0))), [spec['name']] * n))
    out = parts[0]
    for part in parts[1:]:
        out = _cat_eps(out, part)
    return out


def suite_tests():
    reps, seed0 = RL['SEARCH']['N_TEST_REP'], RL['SEEDS']['TESTS']
    Ds, names = [], []
    for key, (_, D) in Sc.TESTS.items():
        Ds.extend([D[0]] * reps)
        names.extend([key] * reps)
    D = np.stack(Ds)
    n = len(Ds)
    noise = np.stack([np.random.RandomState(seed0 + i).standard_normal((T_TOTAL, N_PARAMS))
                      for i in range(n)])
    act = np.abs(D).max(axis=1) > 0
    return _episode(O.product_params(O.BASE_PRODUCT, n), D, act, noise, np.ones(n), names)


def to_device(ep, dev):
    dt = _dt(dev)
    tt = lambda a: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
    return {'P': {k: tt(v) for k, v in ep['P'].items()}, 'D': tt(ep['D']),
            'noise': tt(ep['noise']), 'ns': tt(ep['ns']),
            't0': torch.as_tensor(ep['t0'], dtype=torch.long, device=dev),
            'act': torch.as_tensor(ep['act'], dtype=torch.bool, device=dev),
            'np': {'t0': np.asarray(ep['t0']), 'quiet': np.asarray(ep['quiet']),
                   'names': ep['names'], 'act': np.asarray(ep['act'])}}


def make_suites(dev, which=('nominal', 'dr', 'ood', 'critical')):
    build = {'nominal': suite_nominal, 'dr': suite_dr, 'ood': suite_ood,
             'critical': suite_tests, 'val': suite_val}
    return {key: to_device(build[key](), dev) for key in which}


class RLEnv:
    """Batched differentiable-device environment for the physical ODE and sensors."""

    def __init__(self, dev, reward=True, hybrid=False, **_):
        self.dev, self.dt, self.reward_on = dev, _dt(dev), reward
        self.hybrid = bool(hybrid)
        self.nom = {k: torch.as_tensor(v, dtype=self.dt, device=dev)
                    for k, v in O.product_params(O.BASE_PRODUCT, 1).items()}
        self.base_pid = PIDBaseline() if self.hybrid else None

    def reset(self, ep):
        self.ep = ep
        self.pb = PlantBatch(ep['P'], ep['D'], ep['noise'], ep['ns'],
                             xp=torch, dev=self.dev, dt=self.dt)
        self.B, self.N = self.pb.B, self.pb.N
        self.u_last = torch.zeros((self.B, N_PARAMS), dtype=self.dt, device=self.dev)
        if self.base_pid is not None:
            self.base_pid.reset(self)

    @property
    def t(self):
        return self.pb.t

    @property
    def E(self):
        return G - self.pb.N.mean(dim=2)

    def window(self, feat=None):
        return (self.pb.window(WINDOW).float() - 0.5) * 2.0

    def extra(self, head=None, per_ch=True):
        return torch.zeros((self.B, 0), dtype=torch.float32, device=self.dev)

    def priv(self):
        P, nom = self.ep['P'], self.nom
        lg = lambda k: torch.log(P[k] / nom[k])
        cols = [lg('kx')[:, 0], lg('kx')[:, 1], lg('kf')[:, 0], lg('kf')[:, 1],
                lg('kv')[:, 0], lg('kv')[:, 1], lg('kh'), lg('kag'),
                lg('Tth')[:, 0], lg('Tth')[:, 1], lg('Cf'), lg('Cp'),
                lg('kw')[:, 0], lg('kw')[:, 1], torch.log(self.pb.ns),
                torch.full_like(self.pb.ns, self.pb.t / T_TOTAL)]
        return (torch.stack(cols, dim=1) * 2.0).float()

    def step(self, u):
        action = u.to(self.dt)
        residual = None
        if self.hybrid:
            h = RL['HYBRID']
            residual = torch.clamp(action, -h['RESIDUAL_MAX'], h['RESIDUAL_MAX'])
            requested = torch.clamp(self.base_pid.act(self) + h['ALPHA'] * residual, -1.0, 1.0)
            previous = self.u_last
            applied = torch.clamp(
                previous + torch.clamp(requested - previous,
                                       -h['ACTUATOR_DU_MAX'], h['ACTUATOR_DU_MAX']),
                -1.0, 1.0)
            du = applied - previous
            self.u_last = applied
            self.pb.step(applied)
        else:
            applied = action
            du = applied - self.u_last
            self.u_last = applied
            self.pb.step(applied)
        return self._reward_channel(applied, du, residual) if self.reward_on else None

    def _reward_channel(self, u, du, residual=None):
        c, ep, dt = RL['REWARD_CH'], self.ep, self.dt
        true_error = self.pb.Y_TRUE[:, self.pb.t]
        process_error = 0.5 * torch.tanh(true_error / (2.0 * S_MIN))
        ay = process_error.abs()
        static_tail = float(self.pb.t >= T_TOTAL - c['STATIC_TAIL'])
        quiet = ~(ep['act'] & (ep['t0'] <= self.pb.t).unsqueeze(1))
        quiet_episode = ~ep['act'].any(dim=1, keepdim=True)
        false_alarm = quiet & ((ay < c['FA_BAND']) | quiet_episode)
        reward = (-c['A'] * torch.clamp(ay, max=0.45) / 0.05
                  -c['B'] * torch.log1p(ay / 0.01)
                  -c['OUT'] * torch.clamp(torch.relu(ay - 0.45), max=0.5) / 0.05
                  +c['BONUS'] * (ay < 0.02).to(dt)
                  -c['FA'] * false_alarm.to(dt)
                  * torch.relu(u.abs() - c['FA_THR']) / 0.05
                  -c['STATIC'] * true_error.abs() * static_tail
                  -c['U'] * u ** 2 - c['DU'] * (du / 0.5) ** 2)
        if residual is not None:
            h = RL['HYBRID']
            reward = reward - h['RESIDUAL_PENALTY'] * (residual / h['RESIDUAL_MAX']) ** 2
        return (reward / c.get('SCALE', 1.0)).float()


def pid_gains():
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuned', 'pid_ode.json')
    if not os.path.exists(path):
        import ode_regulators as R
        pid = R.tune_pid(O.BASE_PRODUCT)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'kp': pid.kp.tolist(), 'ki': pid.ki.tolist(), 'kd': pid.kd.tolist()}, f)
    with open(path, encoding='utf-8') as f:
        return json.load(f)


class PIDBaseline:
    need_pid = False

    def reset(self, env):
        from ode_regulators import DB
        gains = pid_gains()
        mk = lambda v: torch.as_tensor(v, dtype=env.dt, device=env.dev)
        self.kp, self.ki, self.kd, self.db = mk(gains['kp']), mk(gains['ki']), mk(gains['kd']), DB
        self.I = torch.zeros((env.B, N_PARAMS), dtype=env.dt, device=env.dev)
        self.e_prev = torch.zeros_like(self.I)

    def act(self, env):
        n = torch.clamp(env.N[:, env.t], 1e-6, 1.0 - 1e-6)
        e = torch.log(n / (1.0 - n)) * S_MIN
        zero = torch.zeros_like(e)
        p = torch.where(e.abs() > self.db, self.kp * e + self.kd * (e - self.e_prev), zero)
        raw = p + self.I
        u = torch.clamp(raw, -1.0, 1.0)
        sat = ((raw > 1.0) & (e > 0)) | ((raw < -1.0) & (e < 0))
        grow = (e.abs() > self.db) & ~sat
        self.I = torch.clamp(self.I + torch.where(grow, self.ki * e, zero), -1.0, 1.0)
        self.e_prev = e
        return u


@torch.no_grad()
def run_policy(policy, ep, dev, return_true=False):
    hybrid = bool(getattr(policy, 'hybrid', False))
    env = RLEnv(dev, reward=False, hybrid=hybrid)
    env.reset(ep)
    policy.reset(env)
    U = torch.zeros((env.B, T_TOTAL, N_PARAMS), dtype=env.dt, device=dev)
    if hybrid:
        for t in range(T_TOTAL):
            env.step(policy.act(env))
            U[:, t] = env.u_last
    else:
        for t in range(N_STEPS):
            U[:, t] = policy.act(env)
            env.step(U[:, t])
        U[:, -1] = policy.act(env)
    result = (env.E, U, env.N)
    return (*result, env.pb.Y_TRUE) if return_true else result