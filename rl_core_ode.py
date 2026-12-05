"""PPO controller for the batched physical ODE environment in :mod:`rl_env`."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import teacher as TCH
from config import DELTA, G, IDLE_THRESHOLD, N_CONS, N_PARAMS, T_OBS, T_TOTAL, WINDOW
from config_rl import RL, RL_ARCH
from plant_batch import S_MIN
from rl_env import (N_STEPS, PRIV_DIM, PIDBaseline, RLEnv, make_suites, run_policy,
                    sample_episodes, suite_dr, suite_nominal, suite_ood, suite_tests,
                    sample_training_episodes, suite_val, to_device)

LOG2PI = math.log(2 * math.pi)


def _norm(kind, ch):
    if kind == 'layer':
        return nn.GroupNorm(1, ch)
    if kind == 'none':
        return nn.Identity()
    raise ValueError(f"norm={kind!r}: допустимы 'layer', 'none'")


class ChannelNet(nn.Module):
    """Shared temporal encoder; each output sees only its own history and previous command."""

    def __init__(self, hp, extra_dim_=0, emb=8, use_u_prev=False):
        super().__init__()
        self.use_u_prev = bool(use_u_prev)
        c1, c2, c3 = (int(hp[k]) for k in ('c1', 'c2', 'c3'))
        k1, k2, k3 = (int(hp[k]) for k in ('k1', 'k2', 'k3'))
        self.conv1 = nn.Conv1d(1, c1, k1, padding=k1 // 2)
        self.conv2 = nn.Conv1d(c1, c2, k2, padding=k2 // 2)
        self.conv3 = nn.Conv1d(c2, c3, k3, padding=k3 // 2)
        self.n1, self.n2, self.n3 = (_norm(hp['norm'], c) for c in (c1, c2, c3))
        self.res = nn.Conv1d(c2, c3, 1)
        pool = int(hp['pool'])
        self.avg, self.mx = nn.AdaptiveAvgPool1d(pool), nn.AdaptiveMaxPool1d(pool)
        self.skip = max(int(hp.get('skip', 4)), 2)
        self.emb = nn.Embedding(N_PARAMS, emb)
        self.fc1 = nn.Linear(2 * c3 * pool + emb + extra_dim_ + int(self.use_u_prev), int(hp['fc']))
        self.fc2 = nn.Linear(int(hp['fc']), 1)
        self.lin = nn.Linear(self.skip, 1, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x, extra, u_prev=None):
        b = x.shape[0]
        z = x.reshape(b * N_PARAMS, 1, -1)
        h1 = self.relu(self.n1(self.conv1(z)))
        h2 = self.relu(self.n2(self.conv2(h1)))
        h3 = self.relu(self.n3(self.conv3(h2)) + self.res(h2))
        parts = [self.avg(h3).flatten(1), self.mx(h3).flatten(1), self.emb.weight.repeat(b, 1)]
        if extra.shape[1]:
            parts.append(extra.repeat_interleave(N_PARAMS, dim=0))
        if self.use_u_prev:
            if u_prev is None or u_prev.shape != (b, N_PARAMS):
                raise ValueError(f'Ожидается u_prev формы {(b, N_PARAMS)}')
            parts.append(u_prev.reshape(b * N_PARAMS, 1))
        out = self.fc2(self.relu(self.fc1(torch.cat(parts, dim=1))))
        out = out + self.lin(z[:, 0, -self.skip:])
        return out.reshape(b, N_PARAMS)


class SharedWindowMLP(nn.Module):
    """Parameter-shared per-channel MLP over the same fixed observation window."""

    def __init__(self, hp, extra_dim_=0, emb=8):
        super().__init__()
        self.skip = max(int(hp.get('skip', 4)), 2)
        hidden = int(hp.get('hidden', 64))
        self.emb = nn.Embedding(N_PARAMS, emb)
        self.fc1 = nn.Linear(WINDOW + emb + extra_dim_, hidden)
        self.fc_mid = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.lin = nn.Linear(self.skip, 1, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x, extra, u_prev=None):
        batch = x.shape[0]
        rows = x.reshape(batch * N_PARAMS, WINDOW)
        parts = [rows, self.emb.weight.repeat(batch, 1)]
        if extra.shape[1]:
            parts.append(extra.repeat_interleave(N_PARAMS, dim=0))
        hidden = self.relu(self.fc1(torch.cat(parts, dim=1)))
        hidden = hidden + self.relu(self.fc_mid(hidden))
        out = self.fc2(hidden) + self.lin(rows[:, -self.skip:])
        return out.reshape(batch, N_PARAMS)


class LightweightResidualCNN(nn.Module):
    """Small per-channel CNN with a residual temporal block and linear bypass."""

    def __init__(self, hp, extra_dim_=0, emb=8):
        super().__init__()
        channels = int(hp.get('channels', 16))
        kernel = int(hp.get('kernel', 3))
        self.skip = max(int(hp.get('skip', 4)), 2)
        self.conv1 = nn.Conv1d(1, channels, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=kernel // 2)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.emb = nn.Embedding(N_PARAMS, emb)
        self.fc1 = nn.Linear(4 * channels + emb + extra_dim_, int(hp.get('hidden', 64)))
        self.fc2 = nn.Linear(int(hp.get('hidden', 64)), 1)
        self.lin = nn.Linear(self.skip, 1, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x, extra, u_prev=None):
        batch = x.shape[0]
        rows = x.reshape(batch * N_PARAMS, 1, WINDOW)
        first = self.relu(self.conv1(rows))
        hidden = self.relu(self.conv2(first) + first)
        pooled = self.pool(hidden).flatten(1)
        parts = [pooled, self.emb.weight.repeat(batch, 1)]
        if extra.shape[1]:
            parts.append(extra.repeat_interleave(N_PARAMS, dim=0))
        out = self.fc2(self.relu(self.fc1(torch.cat(parts, dim=1))))
        out = out + self.lin(rows[:, 0, -self.skip:])
        return out.reshape(batch, N_PARAMS)


def _build_channel_network(hp, extra_dim):
    variant = hp.get('variant', 'channel_cnn')
    if variant == 'channel_cnn':
        return ChannelNet(hp, extra_dim, use_u_prev=bool(hp.get('use_u_prev', False)))
    if variant == 'shared_mlp':
        return SharedWindowMLP(hp, extra_dim)
    if variant == 'light_residual_cnn':
        return LightweightResidualCNN(hp, extra_dim)
    raise ValueError(f'unknown channel network variant: {variant!r}')


class ActorCritic(nn.Module):
    """Channel-wise actor and privileged channel-wise critic."""

    def __init__(self, hp, hybrid=False):
        super().__init__()
        self.hp, self.head, self.per_ch = dict(hp), hp.get('head', 'delta'), True
        self.hybrid = bool(hybrid)
        self.use_u_prev = bool(hp.get('use_u_prev', False))
        actor_hp = dict(hp)
        if self.hybrid:
            actor_hp['use_u_prev'] = False
        critic_hp = dict(hp)
        critic_hp['use_u_prev'] = False
        self.priv_critic = RL['PPO']['PRIV_CRITIC']
        self.actor = _build_channel_network(actor_hp, 0)
        self.critic = _build_channel_network(
            critic_hp, (PRIV_DIM if self.priv_critic else 0) + N_PARAMS)
        self.log_std = nn.Parameter(torch.full(
            (N_PARAMS,), float(RL['HYBRID']['LOG_STD_INIT'] if self.hybrid
                               else RL['PPO']['LOG_STD_INIT'])))
        if self.hybrid:
            nn.init.zeros_(self.actor.fc2.weight)
            if self.actor.fc2.bias is not None:
                nn.init.zeros_(self.actor.fc2.bias)
            nn.init.zeros_(self.actor.lin.weight)
        else:
            nn.init.zeros_(self.actor.lin.weight)
            nn.init.orthogonal_(self.actor.fc2.weight, 0.01)
            nn.init.zeros_(self.actor.fc2.bias)

    def value(self, x, extra, priv, ul):
        z = torch.cat([priv, ul], dim=1) if self.priv_critic else ul
        return self.critic(x, z)


def soft_deadzone(u, threshold):
    if threshold <= 0.0:
        return u
    return torch.sign(u) * torch.relu(u.abs() - threshold)


def command(head, raw, u_prev, u_pid=None, deadzone=True):
    h = RL['HEAD']
    du = h['DU_MAX'] * torch.tanh(raw)
    if deadzone:
        du = soft_deadzone(du, h['DEADZONE_DU'])
    return torch.clamp(u_prev + du, -1.0, 1.0)


def hybrid_local_gain_scale(actor, features, local_gain_limit=None, residual_max=None,
                            u_prev=None):
    """Compute the shared per-sample Jacobian limiter used in hybrid rollout/evaluation."""
    hybrid = RL['HYBRID']
    local_gain_limit = float(hybrid['LOCAL_GAIN_LIMIT'] if local_gain_limit is None
                             else local_gain_limit)
    residual_max = float(hybrid['RESIDUAL_MAX'] if residual_max is None else residual_max)
    if not np.isfinite(local_gain_limit) or local_gain_limit <= 0.0 or residual_max <= 0.0:
        raise ValueError('hybrid local-gain and residual limits must be positive and finite')
    use_u_prev = bool(getattr(actor, 'use_u_prev', False))
    with torch.enable_grad():
        x = features.detach().requires_grad_(True)
        previous = None
        if use_u_prev:
            previous = (torch.zeros((len(x), N_PARAMS), dtype=x.dtype, device=x.device)
                        if u_prev is None else u_prev.detach())
            previous.requires_grad_(True)
        empty = torch.zeros((len(x), 0), dtype=x.dtype, device=x.device)
        raw = actor(x, empty, previous)
        residual = residual_max * torch.tanh(raw)
        norm_squared = torch.zeros(len(x), dtype=x.dtype, device=x.device)
        inputs = (x, previous) if use_u_prev else (x,)
        for channel in range(N_PARAMS):
            gradients = torch.autograd.grad(
                residual[:, channel].sum(), inputs,
                retain_graph=channel + 1 < N_PARAMS, allow_unused=True)
            if gradients[0] is not None:
                norm_squared += gradients[0].reshape(len(x), -1).square().sum(dim=1)
            if use_u_prev and gradients[1] is not None:
                norm_squared += gradients[1].square().sum(dim=1)
        local_norm = torch.sqrt(norm_squared)
        scale = torch.clamp(local_gain_limit / local_norm.clamp_min(1e-12), max=1.0)
    return scale.detach(), local_norm.detach(), residual.detach()


_TH = {}


def teacher_du(w, u_prev=None):
    th = _TH.get(w.device)
    if th is None:
        th = {k: torch.as_tensor(RL['TEACHER'][k], dtype=torch.float32, device=w.device)
              for k in ('kp0', 'kp1', 'ki')}
        _TH[w.device] = th
    return TCH.teacher_du(w, th, 0.9 * RL['HEAD']['DU_MAX'], xp=torch,
                          error_deadband=RL['TEACHER']['E_DEADBAND'],
                          error_window=RL['TEACHER']['E_DEADBAND_WINDOW'],
                          u_prev=u_prev,
                          unwind_gain=RL['TEACHER']['UNWIND_GAIN'],
                          unwind_error_min=RL['TEACHER']['UNWIND_ERROR_MIN'],
                          polarity=RL['TEACHER']['POLARITY'],
                          error_direction=RL['TEACHER']['ERROR_DIRECTION'],
                          error_release_scale=RL['TEACHER']['ERROR_RELEASE_SCALE'],
                          persistence_window=RL['TEACHER']['PERSISTENCE_WINDOW'],
                          derivative_scale=RL['TEACHER']['DERIVATIVE_SCALE'],
                          release_persistence_window=RL['TEACHER']['RELEASE_PERSISTENCE_WINDOW'],
                          release_deadband=RL['TEACHER']['RELEASE_DEADBAND'],
                          fast_persistence_window=RL['TEACHER']['FAST_PERSISTENCE_WINDOW'],
                          fast_error_threshold=RL['TEACHER']['FAST_ERROR_THRESHOLD'],
                          fast_trend_window=RL['TEACHER']['FAST_TREND_WINDOW'],
                          fast_trend_threshold=RL['TEACHER']['FAST_TREND_THRESHOLD'],
                          fast_gate_channels=RL['TEACHER']['FAST_GATE_CHANNELS'])


def gauss_logp(raw, mu, log_std):
    return -0.5 * ((raw - mu) / log_std.exp()) ** 2 - log_std - 0.5 * LOG2PI


def normalize_advantages(adv):
    """Normalize each channel independently across the minibatch."""
    mean = adv.mean(dim=0, keepdim=True)
    std = adv.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-8)
    return (adv - mean) / std


class RLPolicy:
    """Deterministic actor wrapper for evaluation on a device."""
    need_pid = False

    def __init__(self, ac, feat=None, hybrid=None):
        self.ac, self.head, self.feat = ac.eval(), ac.head, feat or RL['FEAT']
        self.hybrid = ac.hybrid if hybrid is None else bool(hybrid)

    def reset(self, env):
        pass

    def act(self, env):
        features, extra = env.window(self.feat), env.extra()
        raw = self.ac.actor(features, extra,
                            env.u_last.float() if self.ac.use_u_prev else None)
        if self.hybrid:
            residual = RL['HYBRID']['RESIDUAL_MAX'] * torch.tanh(raw.to(env.dt))
            if RL['HYBRID'].get('APPLY_LOCAL_GAIN_LIMIT', False):
                scale, _, _ = hybrid_local_gain_scale(self.ac.actor, features)
                residual = residual * scale[:, None].to(env.dt)
            return torch.clamp(residual, -RL['HYBRID']['RESIDUAL_MAX'],
                               RL['HYBRID']['RESIDUAL_MAX'])
        return command(self.head, raw.to(env.dt), env.u_last)


class RLRegulator:
    """Numpy-facing controller used by GUI and closed-loop experiments."""
    need_pid = False

    def __init__(self, ac):
        self.ac = ac.cpu().float().eval()

    def reset(self, B):
        self.hist = np.zeros((B, T_TOTAL, N_PARAMS), dtype=np.float32)
        self.u = torch.zeros((B, N_PARAMS))

    @torch.no_grad()
    def act(self, N, t=0):
        self.hist[:, t] = N
        idx = np.maximum(np.arange(t - WINDOW + 1, t + 1), 0)
        w = torch.from_numpy(np.ascontiguousarray(
            (self.hist[:, idx].transpose(0, 2, 1) - 0.5) * 2.0)).float()
        raw = self.ac.actor(w, torch.zeros((w.shape[0], 0)),
                            self.u if self.ac.use_u_prev else None)
        self.u = command(self.ac.head, raw, self.u)
        return self.u.numpy().astype(float)


def cl_metrics(E, U, N, ep_np):
    m = RL['METRIC']
    fa_threshold = RL['REWARD_CH']['FA_THR']
    t0s, quiet, names = ep_np['t0'], ep_np['quiet'], ep_np['names']
    act = ep_np.get('act', np.zeros((len(t0s), N_PARAMS), dtype=bool))
    rows = []
    for b in range(len(t0s)):
        t0 = int(t0s[b])
        e, u = E[b, t0:t0 + T_OBS], U[b, t0:t0 + T_OBS]
        ez = N[b, t0:t0 + T_OBS] - G
        n = len(e)
        inactive = ~act[b]
        fac = (float(np.mean((np.abs(u[:, inactive]) > fa_threshold).any(axis=1)))
               if inactive.any() else 0.0)
        if quiet[b]:
            rows.append({'name': names[b], 'quiet': True,
                         'FA': float(np.mean(np.abs(u).max(axis=1) > fa_threshold)), 'FAC': fac})
            continue
        ok = np.abs(e) <= DELTA
        settled = (np.lib.stride_tricks.sliding_window_view(ok, N_CONS).all(axis=1)
                   if n >= N_CONS else np.zeros(1, dtype=bool))
        sign = np.sign(e[1:6].mean())
        os_ = max(0.0, float((-sign * e[m['OS_FROM']:]).max())) if sign != 0 and n > m['OS_FROM'] else 0.0
        tail = ez[-int(m['ST_TAIL']):]
        st = float(np.abs(tail[:, act[b]].mean(axis=0)).mean()) if act[b].any() else 0.0
        rows.append({'name': names[b], 'quiet': False, 'ST': st, 'FAC': fac,
                     'IAE': float(np.abs(e).sum()),
                     'TS': float(settled.argmax()) if settled.any() else float(n),
                     'OS': os_, 'EN': float((u ** 2).sum(axis=1).mean()),
                     'ZE': float(np.maximum(np.abs(ez) - DELTA, 0.0).sum(axis=1).mean())})
    return _aggregate(rows)


def _aggregate(rows, by_name=True):
    m = RL['METRIC']
    dist = [r for r in rows if not r['quiet']]
    qt = [r for r in rows if r['quiet']]
    mean = lambda rs, k: float(np.mean([r[k] for r in rs])) if rs else 0.0
    out = {k: mean(dist, k) for k in ('IAE', 'TS', 'OS', 'EN', 'ZE', 'ST')}
    out['FA'] = mean(qt, 'FA')
    out['FAC'] = mean(rows, 'FAC')
    out['J'] = (m['W_IAE'] * out['IAE'] + m['W_TS'] * out['TS'] / T_OBS
                + m['W_OS'] * out['OS'] + m['W_EN'] * out['EN']
                + m['W_FA'] * out['FA'] + m['W_ZE'] * out['ZE']
                + m['W_ST'] * out['ST'] + m['W_FAC'] * out['FAC'])
    if by_name:
        out['by_name'] = {name: _aggregate([r for r in rows if r['name'] == name], False)
                          for name in dict.fromkeys(r['name'] for r in rows)}
    return out


def rl_evaluate(policy, ep, dev):
    E, U, N = run_policy(policy, ep, dev)
    return cl_metrics(E.cpu().numpy(), U.cpu().numpy(), N.cpu().numpy(), ep['np'])


class PPO:
    """PPO trainer; rollout physics and sensor normalization remain on the selected device."""

    def __init__(self, arch, train_hp, dev, seed, log=print, hybrid=False):
        self.dev, self.cfg, self.log = dev, RL['PPO'], log
        self.hybrid = bool(hybrid)
        torch.manual_seed(seed)
        self.rng = np.random.RandomState(seed)
        self.ac = ActorCritic(arch, hybrid=self.hybrid).to(dev)
        self.head, self.feat = arch['head'], RL['FEAT']
        self.n_env = int(self.cfg['N_ENVS'].get(dev.type, 64))
        self.env = RLEnv(dev, reward=True, hybrid=self.hybrid)
        self.cuda = dev.type == 'cuda'
        lr0 = float(train_hp['LR'])
        self.params = list(self.ac.parameters())
        self.opt = optim.Adam(self.params, lr=torch.tensor(lr0, device=dev) if self.cuda else lr0,
                              weight_decay=float(train_hp['WEIGHT_DECAY']),
                              capturable=self.cuda, foreach=self.cuda or None)
        s, b, e = N_STEPS, self.n_env, 0
        z = lambda *shape: torch.zeros(shape, device=dev)
        vs = (s, b, N_PARAMS)
        self.obs, self.ext, self.prv = z(s, b, N_PARAMS, WINDOW), z(s, b, e), z(s, b, PRIV_DIM)
        self.raw, self.logp, self.val = z(s, b, N_PARAMS), z(*vs), z(*vs)
        self.rew, self.adv, self.ret = z(*vs), z(*vs), z(*vs)
        self.ulb = z(s, b, N_PARAMS)
        n = s * b
        vn = (n, N_PARAMS)
        self.f = {'obs': self.obs.view(n, N_PARAMS, WINDOW), 'ext': self.ext.view(n, e),
                  'prv': self.prv.view(n, PRIV_DIM), 'raw': self.raw.view(n, N_PARAMS),
                  'logp': self.logp.view(*vn), 'adv': self.adv.view(*vn),
                  'ret': self.ret.view(*vn), 'ul': self.ulb.view(n, N_PARAMS)}
        batch_size = int(train_hp['BATCH_SIZE'])
        if dev.type == 'cpu':
            batch_size = min(batch_size, 1024)
        self.mb = min(batch_size, n)
        self.nb = n // self.mb
        self.idx2d = torch.randperm(n, device=dev)[:self.nb * self.mb].view(self.nb, self.mb).clone()
        self.k = torch.zeros(1, dtype=torch.long, device=dev)
        self.pg_coef = torch.ones((), device=dev)
        self.bc_coef = torch.full((), float(self.cfg.get('BC_COEF', 0.0)), device=dev)
        teacher_du(torch.zeros((1, N_PARAMS, WINDOW), device=dev))
        self.kl_acc = torch.zeros((), device=dev)
        self.use_graph = self.cuda and self.cfg['CUDA_GRAPH']
        self.graph, self.iter, self.vf_warmup = None, 0, 0

    def _imitate_teacher(self):
        if self.hybrid:
            raise RuntimeError('teacher imitation is not enabled for residual-PID candidates')
        cfg, dev, h = RL['IMIT'], self.dev, RL['HEAD']
        env = RLEnv(dev, reward=False)
        xs, us, ys = [], [], []
        left = int(cfg['EPISODES'])
        with torch.no_grad():
            while left > 0:
                nb = min(self.n_env, left)
                strength = None if cfg['DR'] else 0.0
                ep = to_device(sample_training_episodes(self.rng, nb, strength), dev)
                env.reset(ep)
                for _ in range(N_STEPS):
                    w = env.window(self.feat)
                    u_prev = env.u_last.float()
                    du = teacher_du(w, u_prev if self.ac.use_u_prev else None)
                    xs.append(w)
                    us.append(u_prev)
                    ys.append(du)
                    u = torch.clamp(env.u_last + soft_deadzone(du, h['DEADZONE_DU']).to(env.dt), -1.0, 1.0)
                    env.step(u)
                left -= nb
        X, U_PREV, Y = torch.cat(xs), torch.cat(us), torch.cat(ys)
        opt = optim.Adam(self.ac.actor.parameters(), lr=float(cfg['LR']))
        n, bs = len(X), int(cfg['BATCH'])
        no_extra = torch.zeros((bs, 0), device=dev)
        for epoch in range(int(cfg['EPOCHS'])):
            perm = torch.randperm(n, device=dev)
            total = torch.zeros((), device=dev)
            for i in range(0, n - bs + 1, bs):
                idx = perm[i:i + bs]
                u_prev = U_PREV[idx] if self.ac.use_u_prev else None
                pred = h['DU_MAX'] * torch.tanh(self.ac.actor(X[idx], no_extra, u_prev))
                loss = (((pred - Y[idx]) / 0.02) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.ac.actor.parameters(), 1.0)
                opt.step()
                total += loss.detach()
            if epoch == 0 or (epoch + 1) % 10 == 0:
                self.log(f"  имитация: эпоха {epoch + 1}, loss = {total.item() / max(1, n // bs):.5f}")
        with torch.no_grad():
            self.ac.log_std.fill_(float(cfg['LOG_STD_AFTER']))
        self.vf_warmup = int(cfg['VF_WARMUP_ITERS'])

    def pretrain_imitation(self):
        return self._imitate_teacher()

    @torch.no_grad()
    def collect(self):
        env, ac = self.env, self.ac
        env.reset(to_device(sample_training_episodes(self.rng, self.n_env), self.dev))
        ac.eval()
        std = ac.log_std.exp()
        for t in range(N_STEPS):
            x, e, p = env.window(self.feat), env.extra(), env.priv()
            ul = env.u_last.float()
            mu = ac.actor(x, e, ul if ac.use_u_prev else None)
            raw = mu + std * torch.randn_like(mu)
            self.obs[t], self.ext[t], self.prv[t] = x, e, p
            self.raw[t], self.ulb[t] = raw, ul
            self.logp[t] = gauss_logp(raw, mu, ac.log_std)
            self.val[t] = ac.value(x, e, p, ul)
            if self.hybrid:
                action = RL['HYBRID']['RESIDUAL_MAX'] * torch.tanh(raw.to(env.dt))
                if RL['HYBRID'].get('APPLY_LOCAL_GAIN_LIMIT', False):
                    scale, _, _ = hybrid_local_gain_scale(ac.actor, x)
                    action = action * scale[:, None].to(env.dt)
                action = torch.clamp(action, -RL['HYBRID']['RESIDUAL_MAX'],
                                     RL['HYBRID']['RESIDUAL_MAX'])
            else:
                action = command(self.head, raw.to(env.dt), env.u_last)
            self.rew[t] = env.step(action)
        last = ac.value(env.window(self.feat), env.extra(), env.priv(), env.u_last.float())
        advantage = torch.zeros_like(self.val[0])
        for t in reversed(range(N_STEPS)):
            nv = last if t == N_STEPS - 1 else self.val[t + 1]
            advantage = (self.rew[t] + self.cfg['GAMMA'] * nv - self.val[t]
                         + self.cfg['GAMMA'] * self.cfg['LAMBDA'] * advantage)
            self.adv[t] = advantage
        self.ret.copy_(self.adv + self.val)
        return self.rew.sum(0).mean()

    def _step(self):
        f, c = self.f, self.cfg
        idx = self.idx2d.index_select(0, self.k).view(-1)
        x, e, p = (f[k].index_select(0, idx) for k in ('obs', 'ext', 'prv'))
        ul = f['ul'].index_select(0, idx)
        raw, lp_old = f['raw'].index_select(0, idx), f['logp'].index_select(0, idx)
        adv, ret = f['adv'].index_select(0, idx), f['ret'].index_select(0, idx)
        adv = normalize_advantages(adv)
        mu = self.ac.actor(x, e, ul if self.ac.use_u_prev else None)
        lp = gauss_logp(raw, mu, self.ac.log_std)
        ratio = torch.exp(lp - lp_old)
        pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - c['CLIP'], 1 + c['CLIP']) * adv).mean()
        vf = ((self.ac.value(x, e, p, ul) - ret) ** 2).mean()
        ent = (self.ac.log_std + 0.5 * (LOG2PI + 1.0)).sum()
        loss = self.pg_coef * pg + c['VF_COEF'] * vf - c['ENT_COEF'] * ent
        if self.hybrid:
            bc = torch.zeros((), device=self.dev)
        else:
            teacher_prev = ul if self.ac.use_u_prev else None
            bc = (((RL['HEAD']['DU_MAX'] * torch.tanh(mu) - teacher_du(x, teacher_prev)) / 0.02) ** 2).mean()
        loss = loss + self.bc_coef * bc
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.ac.actor.parameters(), c['MAX_GRAD'])
        torch.nn.utils.clip_grad_norm_(self.ac.critic.parameters(), c['MAX_GRAD'])
        torch.nn.utils.clip_grad_norm_([self.ac.log_std], c['MAX_GRAD'])
        self.opt.step()
        with torch.no_grad():
            self.ac.log_std.clamp_(min=float(c['LOG_STD_MIN']))
        self.kl_acc.add_((lp_old - lp).mean().detach())
        self.k.add_(1)

    def _runner(self):
        if not self.use_graph:
            return self._step
        if self.graph is None:
            snap = {k: v.clone() for k, v in self.ac.state_dict().items()}
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step()
            with torch.no_grad():
                for key, value in self.ac.state_dict().items():
                    value.copy_(snap[key])
                for state in self.opt.state.values():
                    for value in state.values():
                        value.zero_()
        return self.graph.replay

    def update(self):
        run, n, kl = self._runner(), self.f['obs'].shape[0], 0.0
        for _ in range(int(self.cfg['EPOCHS'])):
            self.idx2d.copy_(torch.randperm(n, device=self.dev)[:self.nb * self.mb].view(self.nb, self.mb))
            self.k.zero_()
            self.kl_acc.zero_()
            self.ac.train()
            for _ in range(self.nb):
                run()
            kl = self.kl_acc.item() / self.nb
            if kl > self.cfg['TARGET_KL']:
                break
        return kl

    def iterate(self):
        ret = self.collect()
        self.pg_coef.fill_(0.0 if self.iter < self.vf_warmup else 1.0)
        kl = self.update()
        self.iter += 1
        return {'ret': ret.item(), 'kl': kl}


SUITE_TITLES = {
    'nominal': 'Номинальный объект',
    'dr': 'Рандомизированные объекты (обучающие диапазоны)',
    'ood': 'Объекты вне обучающих диапазонов',
    'critical': 'Тестовая выборка T1-T12 (не участвует в обучении)',
}


def _ms(vals):
    return float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0


def print_report(results, log=print):
    keys = ('IAE', 'TS', 'OS', 'EN', 'ZE', 'ST', 'FA', 'FAC', 'J')
    for suite, title in SUITE_TITLES.items():
        rows = [(name, result[suite]) for name, result in results.items() if suite in result]
        if not rows:
            continue
        log(f'\n--- {title} ---')
        log(f"{'регулятор':<28}" + ''.join(f'{key:>16}' for key in keys))
        for name, runs in rows:
            cells = []
            for key in keys:
                mu, sd = _ms([metric[key] for metric in runs])
                cells.append(f'{mu:>9.3f}' + (f' ±{sd:<5.3f}' if sd else ' ' * 7))
            log(f'{name:<28}' + ''.join(cells))
        if suite in ('critical', 'ood'):
            names = list(rows[0][1][0].get('by_name', {}))
            if names:
                log(f"{'J по ситуациям':<28}" + ''.join(f'{name[:10]:>11}' for name in names))
                for name, runs in rows:
                    log(f'{name:<28}' + ''.join(
                        f"{_ms([metric['by_name'][group]['J'] for metric in runs])[0]:>11.3f}"
                        for group in names))