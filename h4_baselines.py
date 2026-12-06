"""Shared, reproducible controller baselines for the H4 FOPDT benchmark."""

from dataclasses import dataclass

import numpy as np

import plant_fopdt as F


@dataclass(frozen=True)
class PIDTuning:
    kp: np.ndarray
    ki: np.ndarray
    kd: np.ndarray
    objective: float
    evaluations: int


class FOPDTPID:
    """Eight-channel PID with common amplitude, slew, anti-windup and deadband rules."""

    def __init__(self, kp=0.6, ki=0.05, kd=0.0, deadband=0.02,
                 output_limit=1.0, du_limit=0.25, integral_limit=1.0):
        self.kp = self._gains(kp, 'kp')
        self.ki = self._gains(ki, 'ki')
        self.kd = self._gains(kd, 'kd')
        limits = np.asarray([deadband, output_limit, du_limit, integral_limit], dtype=float)
        if not np.isfinite(limits).all() or deadband < 0.0 or min(limits[1:]) <= 0.0:
            raise ValueError('PID limits must be finite and positive; deadband must be nonnegative')
        self.deadband, self.output_limit, self.du_limit, self.integral_limit = limits

    @staticmethod
    def _gains(values, name):
        gains = np.asarray(values, dtype=float)
        if gains.ndim == 0:
            gains = np.full(F.N_X, float(gains))
        if gains.shape != (F.N_X,) or not np.isfinite(gains).all() or np.any(gains < 0.0):
            raise ValueError(f'{name} must be a nonnegative finite scalar or vector of length {F.N_X}')
        return gains.copy()

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        self.integral = np.zeros((int(batch_size), F.N_X))
        self.previous_y = np.zeros_like(self.integral)
        self.u = np.zeros_like(self.integral)

    def act(self, y, t=0):
        measured = np.asarray(y, dtype=float)
        if measured.shape != self.u.shape or not np.isfinite(measured).all():
            raise ValueError('measurement must be finite and match reset batch shape')
        active = np.abs(measured) >= self.deadband
        proportional = np.where(active, self.kp * measured, 0.0)
        derivative = np.where(active, self.kd * (measured - self.previous_y), 0.0)
        raw = proportional + self.integral + derivative
        bounded = np.clip(raw, -self.output_limit, self.output_limit)
        applied = self.u + np.clip(bounded - self.u, -self.du_limit, self.du_limit)
        saturated_with_error = ((raw > self.output_limit) & (measured > 0.0)
                                | (raw < -self.output_limit) & (measured < 0.0)
                                | ((bounded - applied) * measured > 0.0))
        integrate = active & ~saturated_with_error
        self.integral = np.clip(self.integral + np.where(integrate, self.ki * measured, 0.0),
                                -self.integral_limit, self.integral_limit)
        self.previous_y = measured.copy()
        self.u = applied
        return applied.copy()


class FOPDTRLSAdaptivePID:
    """Bounded per-channel ARX RLS that scales a fixed PID's gains online."""

    def __init__(self, pid=None, forgetting_factor=0.99, scale_bounds=(0.5, 2.0),
                 deadband=0.02, excitation_min=0.02, initial_covariance=100.0):
        self.pid = pid or FOPDTPID(deadband=deadband)
        lower, upper = (float(value) for value in scale_bounds)
        if not 0.0 < forgetting_factor <= 1.0 or not 0.0 < lower <= 1.0 <= upper:
            raise ValueError('invalid RLS forgetting factor or scale bounds')
        if deadband < 0.0 or excitation_min < 0.0 or initial_covariance <= 0.0:
            raise ValueError('RLS thresholds must be nonnegative and covariance positive')
        self.forgetting_factor = float(forgetting_factor)
        self.scale_bounds = (lower, upper)
        self.deadband, self.excitation_min = float(deadband), float(excitation_min)
        self.initial_covariance = float(initial_covariance)
        self.base = {name: getattr(self.pid, name).copy() for name in ('kp', 'ki', 'kd')}
        a0 = np.exp(-1.0 / F.BASE_TAU)
        self.reference = np.column_stack((np.full(F.N_X, a0), np.full(F.N_X, -(1.0 - a0) * F.BASE_GAIN)))

    def reset(self, batch_size):
        self.pid.reset(batch_size)
        self.theta = np.broadcast_to(self.reference, (int(batch_size), F.N_X, 2)).copy()
        self.covariance = np.broadcast_to(np.eye(2) * self.initial_covariance,
                                          (int(batch_size), F.N_X, 2, 2)).copy()
        self.previous_y = None
        self.previous_u = np.zeros((int(batch_size), F.N_X))
        self.gain_scale = np.ones((int(batch_size), F.N_X))

    def act(self, y, t=0):
        measured = np.asarray(y, dtype=float)
        if measured.shape != self.previous_u.shape or not np.isfinite(measured).all():
            raise ValueError('measurement must be finite and match reset batch shape')
        if self.previous_y is not None:
            phi = np.stack((self.previous_y, self.previous_u), axis=-1)
            eligible = ((np.maximum(np.abs(self.previous_y), np.abs(measured)) >= self.deadband)
                        & (np.abs(self.previous_u) >= self.excitation_min))
            p_phi = np.einsum('bcij,bcj->bci', self.covariance, phi)
            denominator = self.forgetting_factor + np.einsum('bci,bci->bc', phi, p_phi)
            gain = p_phi / np.maximum(denominator, 1e-12)[..., None]
            innovation = measured - np.einsum('bci,bci->bc', self.theta, phi)
            candidate = self.theta + gain * innovation[..., None]
            phi_p = np.einsum('bci,bcij->bcj', phi, self.covariance)
            covariance = (self.covariance - gain[..., :, None] * phi_p[..., None, :]) / self.forgetting_factor
            covariance = 0.5 * (covariance + covariance.swapaxes(-1, -2))
            self.theta = np.where(eligible[..., None], candidate, self.theta)
            self.covariance = np.where(eligible[..., None, None], covariance, self.covariance)
            reference_b = self.reference[:, 1][None, :]
            estimate_b = self.theta[..., 1]
            valid = (estimate_b * reference_b > 0.0) & (np.abs(estimate_b) >= 0.1 * np.abs(reference_b))
            scale = np.abs(reference_b / np.where(valid, estimate_b, reference_b))
            self.gain_scale = np.where(valid, np.clip(scale, *self.scale_bounds), self.gain_scale)
        for name, base in self.base.items():
            setattr(self.pid, name, self.gain_scale * base[None, :])
        action = self.pid.act(measured, t)
        self.previous_y = measured.copy()
        self.previous_u = action.copy()
        return action


class FOPDTRobustMPC:
    """Scenario-robust finite-horizon MPC over a declared model ensemble.

    It minimizes the mean squared output prediction plus a weighted worst-model
    cost, command-slew regularization, and actuator/slew constraints. The model
    ensemble is fixed before evaluation and does not reveal the active profile.
    """

    def __init__(self, model_ensemble, horizon=6, output_weight=1.0, du_weight=0.2,
                 worst_case_weight=0.5, du_limit=0.25, iterations=24):
        if not model_ensemble:
            raise ValueError('model_ensemble must contain at least one profile')
        if int(horizon) != horizon or horizon < 1 or int(iterations) != iterations or iterations < 1:
            raise ValueError('horizon and iterations must be positive integers')
        if output_weight <= 0.0 or du_weight < 0.0 or worst_case_weight < 0.0 or du_limit <= 0.0:
            raise ValueError('MPC weights and slew limit are invalid')
        self.horizon, self.output_weight = int(horizon), float(output_weight)
        self.du_weight, self.worst_case_weight = float(du_weight), float(worst_case_weight)
        self.du_limit, self.iterations = float(du_limit), int(iterations)
        self.models = []
        for profile in model_ensemble:
            single = {key: np.asarray(value)[0:1].copy() for key, value in profile.items()}
            A, B, C = F.linearize(single, 0)
            self.models.append({'P': single, 'A': A, 'B': B, 'C': C})

    def reset(self, batch_size):
        if int(batch_size) != 1:
            raise ValueError('robust MPC currently evaluates one controlled profile at a time')
        self.states = [F.initial_state(model['P']) for model in self.models]
        self.previous_u = np.zeros((1, F.N_X))
        self.plan = np.zeros((self.horizon, F.N_X))

    def _project(self, flat):
        sequence = np.asarray(flat, dtype=float).reshape(self.horizon, F.N_X).copy()
        previous = self.previous_u[0]
        for tick in range(self.horizon):
            sequence[tick] = np.clip(sequence[tick], -1.0, 1.0)
            sequence[tick] = np.clip(sequence[tick], previous - self.du_limit, previous + self.du_limit)
            previous = sequence[tick]
        return sequence.reshape(-1)

    def act(self, y, t=0):
        measured = np.asarray(y, dtype=float)
        if measured.shape != (1, F.N_X) or not np.isfinite(measured).all():
            raise ValueError('robust MPC expects one finite eight-channel measurement')
        horizon, n = self.horizon, F.N_X
        free_responses, gains = [], []
        for model, state in zip(self.models, self.states):
            state = state.copy()
            state[0, :n] = measured[0]
            A, B, C = model['A'], model['B'], model['C']
            powers = [np.eye(F.N_S)]
            for _ in range(horizon):
                powers.append(powers[-1] @ A)
            free = np.concatenate([(C @ powers[k + 1] @ state[0]) for k in range(horizon)])
            response = np.zeros((horizon * n, horizon * n))
            for k in range(horizon):
                for j in range(k + 1):
                    response[k * n:(k + 1) * n, j * n:(j + 1) * n] = C @ powers[k - j] @ B
            free_responses.append(free)
            gains.append(response)

        difference = np.eye(horizon * n)
        for tick in range(1, horizon):
            difference[tick * n:(tick + 1) * n, (tick - 1) * n:tick * n] = -np.eye(n)
        previous_offset = np.zeros(horizon * n)
        previous_offset[:n] = self.previous_u[0]
        scenario_hessians = [gain.T @ gain for gain in gains]
        worst_hessian = scenario_hessians[int(np.argmax([np.linalg.eigvalsh(value)[-1]
                                                          for value in scenario_hessians]))]
        Q = np.mean(scenario_hessians, axis=0)
        Q += self.worst_case_weight * worst_hessian
        Q += self.du_weight * difference.T @ difference
        eig_max = max(float(np.linalg.eigvalsh(Q)[-1]), 1e-9)
        step_size = 0.45 / eig_max
        candidate = self._project(self.plan.reshape(-1))
        for _ in range(self.iterations):
            predictions = [free + gain @ candidate for gain, free in zip(gains, free_responses)]
            worst_idx = int(np.argmax([prediction @ prediction for prediction in predictions]))
            gradient = 2.0 * np.mean([gain.T @ prediction for gain, prediction in zip(gains, predictions)], axis=0)
            gradient += 2.0 * self.worst_case_weight * gains[worst_idx].T @ predictions[worst_idx]
            gradient += 2.0 * self.du_weight * difference.T @ (difference @ candidate - previous_offset)
            candidate = self._project(candidate - step_size * gradient)
        self.plan = candidate.reshape(horizon, n)
        action = self.plan[0:1].copy()
        zero_disturbance = np.zeros((1, n))
        self.states = [F.advance(state, action, zero_disturbance, t, model['P'])
                       for state, model in zip(self.states, self.models)]
        self.previous_u = action
        self.plan[:-1] = self.plan[1:]
        self.plan[-1] = self.plan[-2] if horizon > 1 else self.plan[-1]
        return action


def simulate_fopdt(P, disturbances, noise, controller, slew_limit=1.0):
    """Run paired batched FOPDT episodes and retain true/measured outputs and applied commands."""
    F.validate_params(P)
    D, noise = np.asarray(disturbances, dtype=float), np.asarray(noise, dtype=float)
    batch = P['K'].shape[0]
    if D.ndim != 3 or D.shape[0] != batch or D.shape[2] != F.N_X:
        raise ValueError('disturbances must have shape (B, T, 8)')
    if noise.shape != D.shape or not np.isfinite(D).all() or not np.isfinite(noise).all():
        raise ValueError('noise must be finite and match disturbances')
    if not np.isfinite(slew_limit) or slew_limit <= 0.0:
        raise ValueError('slew_limit must be finite and positive')
    controller.reset(batch)
    state = F.initial_state(P)
    true = np.zeros_like(D)
    measured = np.zeros_like(D)
    commands = np.zeros_like(D)
    bias = np.asarray(P.get('sensor_bias', np.zeros((batch, F.N_X))), dtype=float)
    multiplier = np.asarray(P.get('sensor_noise_multiplier', np.ones(batch)), dtype=float)
    quantization = np.asarray(P.get('sensor_quantization', np.zeros((batch, F.N_X))), dtype=float)
    sensor_ar = np.asarray(P.get('sensor_ar', np.zeros((batch, F.N_X))), dtype=float)
    if bias.shape != (batch, F.N_X) or quantization.shape != (batch, F.N_X):
        raise ValueError('sensor_bias and sensor_quantization must have shape (B, 8)')
    if sensor_ar.shape != (batch, F.N_X) or multiplier.shape != (batch,):
        raise ValueError('sensor_ar and sensor_noise_multiplier have invalid shapes')
    colored_noise = F.colored_sensor_noise(noise, sensor_ar)
    previous = np.zeros((batch, F.N_X))
    for tick in range(D.shape[1]):
        y = F.outputs(state, previous, D[:, tick], tick, P)
        measured_y = y + bias + colored_noise[:, tick] * (0.04 * multiplier[:, None])
        measured_y = np.where(quantization > 0.0,
                              np.round(measured_y / np.maximum(quantization, 1e-12)) * quantization,
                              measured_y)
        requested = np.asarray(controller.act(measured_y, tick), dtype=float)
        if requested.shape != (batch, F.N_X) or not np.isfinite(requested).all():
            raise ValueError('controller action must be finite with shape (B, 8)')
        applied = previous + np.clip(np.clip(requested, -1.0, 1.0) - previous, -slew_limit, slew_limit)
        true[:, tick], measured[:, tick], commands[:, tick] = y, measured_y, applied
        state = F.advance(state, applied, D[:, tick], tick, P)
        previous = applied
    return {'Y_TRUE': true, 'Y_MEASURED': measured, 'U': commands}


def tune_pid_cmaes(P, disturbances, noise, seed=0, max_iterations=80, population_size=12,
                   initial=(0.6, 0.05, 0.05)):
    """Tune one shared eight-channel PID over a fixed development ensemble with CMA-ES."""
    try:
        import cma
    except ImportError as error:
        raise RuntimeError('CMA-ES tuning requires the declared cma package') from error
    P = {key: np.asarray(value, dtype=float) for key, value in P.items()}
    D, noise = np.asarray(disturbances, dtype=float), np.asarray(noise, dtype=float)
    if D.ndim != 3 or D.shape[0] != P['K'].shape[0] or noise.shape != D.shape:
        raise ValueError('development disturbances/noise must match the profile ensemble')
    x0 = np.log(np.repeat(np.asarray(initial, dtype=float), F.N_X))
    lower = np.repeat(np.log(np.array([0.01, 0.0001, 0.0001])), F.N_X)
    upper = np.repeat(np.log(np.array([10.0, 2.0, 2.0])), F.N_X)
    options = {'seed': int(seed), 'maxiter': int(max_iterations), 'popsize': int(population_size),
               'bounds': [lower.tolist(), upper.tolist()], 'verbose': -9, 'verb_log': 0, 'verb_disp': 0}
    strategy = cma.CMAEvolutionStrategy(x0, 0.5, options)
    evaluations = 0

    def objective(vector):
        nonlocal evaluations
        gains = np.exp(np.asarray(vector)).reshape(3, F.N_X)
        controller = FOPDTPID(*gains)
        result = simulate_fopdt(P, D, noise, controller)
        abs_error = np.abs(result['Y_TRUE'])
        iae = abs_error.mean(axis=(1, 2))
        tail = abs_error[:, -min(20, abs_error.shape[1]):].mean(axis=(1, 2))
        control = np.mean(result['U'] ** 2, axis=(1, 2))
        quiet_channels = np.max(np.abs(D), axis=1) < 1e-12
        false_alarm_count = np.sum((np.abs(result['U']) > 0.1) & quiet_channels[:, None, :])
        false_alarm = false_alarm_count / max(int(quiet_channels.sum()) * D.shape[1], 1)
        evaluations += 1
        return float(np.mean(iae + 2.0 * tail + 0.02 * control) + 10.0 * false_alarm)

    while not strategy.stop():
        candidates = strategy.ask()
        strategy.tell(candidates, [objective(candidate) for candidate in candidates])
    best = np.asarray(strategy.result.xbest)
    gains = np.exp(best).reshape(3, F.N_X)
    return PIDTuning(gains[0], gains[1], gains[2], float(strategy.result.fbest), evaluations)


class _LimitedODEPID:
    """ODE-model PID baseline with the same explicit amplitude and slew limits."""

    def __init__(self, gains, deadband=0.12, du_limit=0.25):
        self.kp, self.ki, self.kd = (np.asarray(value, dtype=float) for value in gains)
        if any(value.ndim not in (1, 2) or value.shape[-1] != 8 or not np.isfinite(value).all()
               for value in (self.kp, self.ki, self.kd)):
            raise ValueError('ODE PID gains must be finite eight-channel vectors or matching batches')
        self.deadband, self.du_limit = float(deadband), float(du_limit)

    def reset(self, batch_size):
        self.integral = np.zeros((batch_size, 8))
        self.previous_error = np.zeros_like(self.integral)
        self.previous_u = np.zeros_like(self.integral)

    def act(self, normalized_measurement):
        import plant_batch as PB

        error = PB.y_from_n(normalized_measurement)
        active = np.abs(error) > self.deadband
        proportional = np.where(active, self.kp * error + self.kd * (error - self.previous_error), 0.0)
        raw = proportional + self.integral
        bounded = np.clip(raw, -1.0, 1.0)
        action = self.previous_u + np.clip(bounded - self.previous_u, -self.du_limit, self.du_limit)
        saturated = (((raw > 1.0) & (error > 0.0)) | ((raw < -1.0) & (error < 0.0))
                     | ((np.abs(action - bounded) > 1e-12) & (action * error > 0.0)))
        integrate = active & ~saturated
        self.integral = np.clip(self.integral + np.where(integrate, self.ki * error, 0.0), -1.0, 1.0)
        self.previous_error = error.copy()
        self.previous_u = action
        return action


def tune_unified_ode_pid_cmaes(products=None, seed=0, max_iterations=80, population_size=12,
                               scenarios=('S1', 'S2', 'S3', 'S4'), horizon=None,
                               profile_params=None):
    """Tune one fixed ODE PID over a product/scenario ensemble on development only.

    ``horizon`` exists for short software smoke tests; scientific tuning should
    use the preregistered full episode horizon and development seed block.
    """
    try:
        import cma
    except ImportError as error:
        raise RuntimeError('CMA-ES tuning requires the declared cma package') from error
    import ode_scenarios as Sc
    import plant_equations as O
    import plant_batch as PB
    from config import IDLE_THRESHOLD, T_START, T_TOTAL

    names = list(products or [name for name in O.PRODUCTS if name != O.NEW_PRODUCT])
    if not names or any(name not in O.PRODUCTS for name in names):
        raise ValueError('products must be a nonempty list of known development products')
    if profile_params is None:
        model_profiles = [(name, O.product_params(name, 1)) for name in names]
    else:
        model_profiles = []
        for item in profile_params:
            if not isinstance(item, dict) or item.get('product') not in O.PRODUCTS:
                raise ValueError('profile_params entries must identify a known product')
            params = {key: np.asarray(value, dtype=float) for key, value in item.get('params', {}).items()}
            if 'kc' not in params or params['kc'].shape != (1, 2):
                raise ValueError('each development profile must contain one valid ODE parameter row')
            if any(value.ndim == 0 or value.shape[0] != 1 or not np.isfinite(value).all()
                   for value in params.values()):
                raise ValueError('development profile parameters must be finite single-row arrays')
            model_profiles.append((item['product'], params))
        if not model_profiles:
            raise ValueError('profile_params must not be empty')
    ticks = T_TOTAL if horizon is None else int(horizon)
    if ticks < 2 or ticks != (T_TOTAL if horizon is None else horizon):
        raise ValueError('horizon must be an integer of at least two ticks')
    allowed = {'S1', 'S2', 'S3', 'S4'}
    if not scenarios or any(name not in allowed for name in scenarios):
        raise ValueError('scenarios must be a nonempty subset of S1-S4')
    rng = np.random.default_rng(seed)
    fixed_inputs = []
    for product_idx, (name, base) in enumerate(model_profiles):
        for scenario_idx, scenario_name in enumerate(scenarios):
            disturbance = Sc.scenario(scenario_name, T=ticks)
            noise = rng.standard_normal((1, ticks, 8))
            fixed_inputs.append((base, disturbance, noise, scenario_name, product_idx, scenario_idx))

    x0 = np.log(np.repeat(np.asarray([0.6, 0.05, 0.05]), 8))
    lower = np.repeat(np.log(np.asarray([0.01, 0.0001, 0.0001])), 8)
    upper = np.repeat(np.log(np.asarray([10.0, 2.0, 2.0])), 8)
    options = {'seed': int(seed), 'maxiter': int(max_iterations), 'popsize': int(population_size),
               'bounds': [lower.tolist(), upper.tolist()], 'verbose': -9, 'verb_log': 0, 'verb_disp': 0}
    strategy = cma.CMAEvolutionStrategy(x0, 0.5, options)
    evaluations = 0

    def objective_population(vectors):
        nonlocal evaluations
        gains = np.exp(np.asarray(vectors, dtype=float)).reshape(-1, 3, 8)
        candidate_count = gains.shape[0]
        losses = np.zeros(candidate_count)
        for base, disturbance, noise, scenario_name, product_idx, scenario_idx in fixed_inputs:
            P = {key: np.broadcast_to(value, (candidate_count,) + value.shape[1:]).copy()
                 for key, value in base.items()}
            D = np.broadcast_to(disturbance, (candidate_count,) + disturbance.shape[1:])
            measurement_noise = np.broadcast_to(noise, D.shape)
            env = PB.PlantBatch(P, D, measurement_noise)
            controller = _LimitedODEPID((gains[:, 0], gains[:, 1], gains[:, 2]))
            controller.reset(candidate_count)
            commands = np.zeros((candidate_count, ticks, 8))
            for tick in range(ticks):
                commands[:, tick] = controller.act(env.N[:, tick])
                env.step(commands[:, tick])
            if scenario_name == 'S4':
                losses += 15.0 * (np.max(np.abs(commands), axis=(1, 2)) > IDLE_THRESHOLD)
            else:
                start = min(T_START, ticks - 1)
                iae = np.abs(env.Y_TRUE[:, start:]).sum(axis=(1, 2))
                tail = np.abs(env.Y_TRUE[:, -min(20, ticks):]).mean(axis=(1, 2))
                losses += iae + 2.0 * tail + 0.02 * np.mean(commands ** 2, axis=(1, 2))
        evaluations += candidate_count
        return losses / len(fixed_inputs)

    while not strategy.stop():
        candidates = strategy.ask()
        strategy.tell(candidates, objective_population(candidates))
    best = np.asarray(strategy.result.xbest)
    gains = np.exp(best).reshape(3, 8)
    return PIDTuning(gains[0], gains[1], gains[2], float(strategy.result.fbest), evaluations)
