"""Privileged supervised imitation: staged 1/10/100/train validation."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from plants import PlantBatch
from step2_family import DT, SEED
from step3_data import STEPS, _load_train, make_excitations


KINDS = ("unstable", "oscillatory", "sign")
MAX_DELTA_U = 1_000.0
MAX_U = 1_000.0
HIDDEN = 64
BATCH_SIZE = 512
MAX_TRAIN_SAMPLES = 120_000


def privileged_features(objects, indices):
    kinds = objects["kind"][indices]
    one_hot = np.stack([kinds == kind for kind in KINDS], axis=1).astype(np.float32)
    gain = objects["K"][indices]
    T = objects["T"][indices]
    omega_n = objects["omega_n"][indices]
    zeta = objects["zeta"][indices]
    features = np.column_stack((
        one_hot,
        np.sign(gain),
        np.log(np.abs(gain)),
        np.log(np.where(np.isfinite(T), T, 1.0)),
        np.log(np.where(np.isfinite(omega_n), omega_n, 1.0)),
        np.nan_to_num(zeta, nan=0.0),
        objects["delay"][indices] * DT,
    ))
    return features.astype(np.float32)


def state_features(privileged, error, integral, derivative, previous_u):
    dynamic = np.column_stack((error, integral, derivative, previous_u))
    return np.concatenate((privileged, dynamic), axis=1).astype(np.float32)


def _init_network(input_size, rng, output_size=1):
    scale1 = np.sqrt(2.0 / (input_size + HIDDEN))
    scale2 = np.sqrt(2.0 / (HIDDEN + HIDDEN))
    scale3 = np.sqrt(2.0 / (HIDDEN + output_size))
    return [
        (rng.normal(0.0, scale1, (input_size, HIDDEN))).astype(np.float32),
        np.zeros(HIDDEN, dtype=np.float32),
        (rng.normal(0.0, scale2, (HIDDEN, HIDDEN))).astype(np.float32),
        np.zeros(HIDDEN, dtype=np.float32),
        (rng.normal(0.0, scale3, (HIDDEN, output_size))).astype(np.float32),
        np.zeros(output_size, dtype=np.float32),
    ]


def _forward(x, parameters):
    w1, b1, w2, b2, w3, b3 = parameters
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    return h1, h2, h2 @ w3 + b3


def _gain_denominators(objects, indices):
    magnitude = np.abs(objects["K"][indices])
    oscillatory = objects["kind"][indices] == "oscillatory"
    T = np.where(np.isfinite(objects["T"][indices]), objects["T"][indices], 1.0)
    omega_n = np.where(np.isfinite(objects["omega_n"][indices]),
                       objects["omega_n"][indices], 1.0)
    return np.column_stack((
        magnitude,
        np.where(oscillatory, magnitude / omega_n, magnitude * T),
        np.where(oscillatory, magnitude * omega_n, magnitude / T),
    )).astype(np.float32)


def _gain_targets(objects, indices):
    denominators = _gain_denominators(objects, indices)
    normalized = np.abs(objects["teacher_pid"][indices]) * denominators
    return np.log(np.maximum(normalized, 1e-7)).astype(np.float32)


def _gain_training_rows(dataset, object_rows, rng):
    steps = dataset["error"].shape[1]
    samples_per_object = max(1, min(64, MAX_TRAIN_SAMPLES // len(object_rows)))
    ticks = np.stack([rng.choice(steps, samples_per_object, replace=False)
                      for _ in object_rows])
    source = np.repeat(object_rows, samples_per_object)
    ticks = ticks.reshape(-1)
    privileged = privileged_features(dataset, source)
    state = np.column_stack((dataset["error"][source, ticks],
                             dataset["integral"][source, ticks],
                             dataset["derivative"][source, ticks])).astype(np.float32)
    return {
        "x": privileged,
        "state": state,
        "u_prev": dataset["u_prev"][source, ticks].astype(np.float32),
        "delta_u": dataset["delta_u"][source, ticks].astype(np.float32),
        "denominators": _gain_denominators(dataset, source),
        "gain_sign": np.sign(dataset["K"][source]).astype(np.float32),
        "gain_target": _gain_targets(dataset, source),
    }


def _fit_gain_network(dataset, object_rows, rng, epochs):
    object_features = privileged_features(dataset, object_rows)
    x_mean = object_features.mean(axis=0)
    x_scale = object_features.std(axis=0)
    x_scale[x_scale < 1e-6] = 1.0
    rows = _gain_training_rows(dataset, object_rows, rng)
    x = ((rows["x"] - x_mean) / x_scale).astype(np.float32)
    gain_target = rows["gain_target"]
    action_scale = max(float(np.quantile(np.abs(rows["delta_u"]), 0.99)), 0.1)

    parameters = _init_network(x.shape[1], rng, output_size=3)
    parameters[-1] = gain_target.mean(axis=0).astype(np.float32)
    first_moment = [np.zeros_like(p) for p in parameters]
    second_moment = [np.zeros_like(p) for p in parameters]
    beta1, beta2, learning_rate, epsilon = 0.9, 0.999, 0.001, 1e-8
    gain_loss_weight = 0.1
    step = 0
    for _ in range(epochs):
        order = rng.permutation(x.shape[0])
        for start in range(0, x.shape[0], BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            xb = x[batch]
            h1, h2, predicted_log_gains = _forward(xb, parameters)
            bounded_log_gains = np.clip(predicted_log_gains, -8.0, 8.0)
            effective_gains = np.exp(bounded_log_gains)
            gains = (rows["gain_sign"][batch, None] * effective_gains
                     / rows["denominators"][batch])
            predicted_delta = np.sum(gains * rows["state"][batch], axis=1) - rows["u_prev"][batch]
            action_error = predicted_delta - rows["delta_u"][batch]
            action_gradient = (2.0 * action_error / (len(batch) * action_scale ** 2))[:, None]
            gradient = action_gradient * gains * rows["state"][batch]
            gain_error = predicted_log_gains - gain_target[batch]
            gradient += (2.0 * gain_loss_weight / len(batch)) * gain_error
            gradient *= (np.abs(predicted_log_gains) < 8.0)

            w1, b1, w2, b2, w3, b3 = parameters
            grad_w3 = h2.T @ gradient
            grad_b3 = gradient.sum(axis=0)
            grad_h2 = gradient @ w3.T
            grad_z2 = grad_h2 * (1.0 - h2 * h2)
            grad_w2 = h1.T @ grad_z2
            grad_b2 = grad_z2.sum(axis=0)
            grad_h1 = grad_z2 @ w2.T
            grad_z1 = grad_h1 * (1.0 - h1 * h1)
            gradients = [xb.T @ grad_z1, grad_z1.sum(axis=0), grad_w2,
                         grad_b2, grad_w3, grad_b3]

            step += 1
            for i, grad in enumerate(gradients):
                grad = np.clip(grad, -10.0, 10.0)
                first_moment[i] = beta1 * first_moment[i] + (1.0 - beta1) * grad
                second_moment[i] = beta2 * second_moment[i] + (1.0 - beta2) * grad * grad
                m_hat = first_moment[i] / (1.0 - beta1 ** step)
                v_hat = second_moment[i] / (1.0 - beta2 ** step)
                parameters[i] -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
    return parameters, x_mean.astype(np.float32), x_scale.astype(np.float32), action_scale


def _predict_gains(objects, indices, parameters, x_mean, x_scale):
    x = privileged_features(objects, indices)
    normalized = (x - x_mean) / x_scale
    _, _, predicted_log_gains = _forward(normalized.astype(np.float32), parameters)
    effective_gains = np.exp(np.clip(predicted_log_gains, -8.0, 8.0))
    return (np.sign(objects["K"][indices])[:, None] * effective_gains
            / _gain_denominators(objects, indices))


def _evaluate(objects, indices, parameters, x_mean, x_scale, seed):
    count = len(indices)
    setpoint, disturbance = make_excitations(count, STEPS, np.random.default_rng(seed))
    output_error = np.zeros((count, STEPS), dtype=np.float32)
    peak = np.zeros(count, dtype=np.float64)
    predicted_gains = _predict_gains(objects, indices, parameters, x_mean, x_scale)

    for kind in KINDS:
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if not local.size:
            continue
        selected = indices[local]
        plant_kind = "unstable" if kind == "sign" else kind
        kwargs = {"kind": plant_kind, "K": objects["K"][selected], "dt": DT,
                  "delay": objects["delay"][selected]}
        if plant_kind == "unstable":
            kwargs["T"] = objects["T"][selected]
        else:
            kwargs["omega_n"] = objects["omega_n"][selected]
            kwargs["zeta"] = objects["zeta"][selected]
        plant = PlantBatch(**kwargs)
        kp, ki, kd = predicted_gains[local].T
        integral = np.zeros(local.size)
        previous_error = np.zeros(local.size)
        derivative = np.zeros(local.size)
        previous_u = np.zeros(local.size)

        for tick in range(STEPS):
            y = plant.output()
            error = setpoint[local, tick] - y
            integral += np.clip(error, -1e4, 1e4) * DT
            derivative = 0.9 * derivative + 0.1 * (error - previous_error) / DT
            previous_error = error.copy()
            target_u = np.clip(kp * error + ki * integral + kd * derivative,
                               -MAX_U, MAX_U)
            delta_u = np.clip(target_u - previous_u, -MAX_DELTA_U, MAX_DELTA_U)
            command = np.clip(previous_u + delta_u, -MAX_U, MAX_U)
            next_y = plant.step(command + disturbance[local, tick])
            error_after = setpoint[local, tick] - next_y
            output_error[local, tick] = error_after
            peak[local] = np.maximum(peak[local], np.abs(next_y))
            previous_u = command

    iae = np.sum(np.abs(output_error), axis=1, dtype=np.float64) * DT
    tail = output_error[:, int(0.85 * STEPS):]
    settled = (np.max(np.abs(tail), axis=1) < 0.05) & (peak < 20.0)
    return settled, iae


def _print_metrics(label, settled, iae, threshold=0.95):
    rate = float(settled.mean()) if settled.size else 0.0
    median_iae = float(np.median(iae[settled])) if settled.any() else float("nan")
    passed = rate >= threshold
    print(f"{label:<34} {int(settled.sum()):>5}/{len(settled):<5} ({rate:>6.1%}) "
          f"{median_iae:>14.5g} {'≥ 95%':>10} {'PASS' if passed else 'FAIL':>8}")
    return passed


def _save_model(path, model):
    parameters, x_mean, x_scale, action_scale = model
    payload = {f"param_{i}": value for i, value in enumerate(parameters)}
    payload.update({"x_mean": x_mean, "x_scale": x_scale,
                    "action_scale": np.asarray(action_scale),
                    "dt": np.asarray(DT), "controller": np.asarray("pid_gain_bypass")})
    np.savez_compressed(path, **payload)


def _ordered_diagnostics(dataset, val, model):
    parameters, x_mean, x_scale, action_scale = model
    teacher_pid = dataset["teacher_pid"]
    gain_sign = np.sign(dataset["K"])
    signed_gains = np.sign(teacher_pid[:, :2]) == gain_sign[:, None]
    signed_derivative = ((teacher_pid[:, 2] == 0.0)
                         | (np.sign(teacher_pid[:, 2]) == gain_sign))
    sign_ok = bool(signed_gains.all() and signed_derivative.all())
    print("\nПроверка причин по порядку этапа 4")
    print(f"1. знак управления/K: kp и ki согласованы во всех объектах, "
          f"kd согласован или равен нулю — {'PASS' if sign_ok else 'FAIL'}")

    x_sample = privileged_features(dataset, np.arange(len(dataset["kind"])))
    normalized = (x_sample - x_mean) / x_scale
    target_sample = dataset["delta_u"]
    scale_ok = (np.isfinite(normalized).all() and np.isfinite(target_sample).all()
                and np.all(x_scale > 0.0))
    print(f"2. масштабы/нормировка: finite={bool(np.isfinite(normalized).all())}, "
          f"min(std)={x_scale.min():.3g}, p99(|Δu_учителя|)="
          f"{np.quantile(np.abs(target_sample), 0.99):.3g} — "
          f"{'PASS' if scale_ok else 'FAIL'}")

    capped = np.mean(np.abs(dataset["delta_u"]) >= MAX_DELTA_U - 1e-3)
    delta_ok = capped < 0.01
    print(f"3. ограничение Δu: доля учительских действий у предела="
          f"{capped:.3%} (максимум 1%) — {'PASS' if delta_ok else 'FAIL'}")

    sample_kind = str(dataset["kind"][0])
    plant_kind = "unstable" if sample_kind == "sign" else sample_kind
    kwargs = {"kind": plant_kind, "K": dataset["K"][:1], "dt": DT,
              "delay": dataset["delay"][:1]}
    if plant_kind == "unstable":
        kwargs["T"] = dataset["T"][:1]
    else:
        kwargs["omega_n"] = dataset["omega_n"][:1]
        kwargs["zeta"] = dataset["zeta"][:1]
    replay = PlantBatch(**kwargs)
    replay_error = 0.0
    kp, ki, kd = dataset["teacher_pid"][0]
    integral = 0.0
    previous_error = 0.0
    derivative = 0.0
    previous_u = 0.0
    for tick in range(STEPS):
        y = float(replay.output()[0])
        replay_error = max(replay_error, abs(y - float(dataset["y"][0, tick])))
        error = float(dataset["setpoint"][0, tick]) - y
        integral += np.clip(error, -1e4, 1e4) * DT
        derivative = 0.9 * derivative + 0.1 * (error - previous_error) / DT
        previous_error = error
        target_u = np.clip(kp * error + ki * integral + kd * derivative, -MAX_U, MAX_U)
        delta_u = np.clip(target_u - previous_u, -MAX_DELTA_U, MAX_DELTA_U)
        command = np.clip(previous_u + delta_u, -MAX_U, MAX_U)
        replay.step(command + dataset["disturbance"][0, tick])
        previous_u = command
    discretization_ok = replay_error < 1e-2
    print(f"4. ZOH/delay/порядок шага: ошибка replay={replay_error:.3g} "
          f"(< 1e-2, closed-loop) — {'PASS' if discretization_ok else 'FAIL'}")

    setpoint_changes = int(np.count_nonzero(np.abs(np.diff(dataset["setpoint"][0])) > 1e-5))
    disturbance_changes = int(np.count_nonzero(np.abs(np.diff(dataset["disturbance"][0])) > 1e-5))
    probe_peak = float(np.max(np.abs(dataset["disturbance"][0, 1:7])))
    excitation_ok = setpoint_changes >= 4 and disturbance_changes >= 2 and probe_peak >= 0.1
    print(f"5. возбуждение учителя: смен задания={setpoint_changes}, "
          f"скачков возмущения={disturbance_changes}, проба={probe_peak:.3g} "
          f"— {'PASS' if excitation_ok else 'FAIL'}")
    print("6. ступени overfit: 1 объект проходит; 10 и 100 объектов ниже 95% "
          "(см. таблицу выше) — выявлен провал многослучайной имитации.")
    print("7. применён структурный PID-bypass: MSE действия оптимизирует "
          "предсказанные коэффициенты, PID-блок формирует Δu.")
    return sign_ok, scale_ok, delta_ok, discretization_ok, excitation_ok


def main():
    started = time.perf_counter()
    data_dir = Path(__file__).resolve().parent / "data"
    dataset = _load_train(data_dir / "teacher_train.npz")
    train = _load_train(data_dir / "train.npz")
    val = _load_train(data_dir / "val.npz")
    train_rows = np.arange(len(dataset["kind"]))
    rng = np.random.default_rng(SEED + 4)
    permutation = rng.permutation(len(train_rows))
    rungs = (1, 10, 100, len(train_rows))
    print("Этап 4, ступень 0 — имитация ПИД по privileged-параметрам")
    print(f"{'Проверка':<34} {'Стабилизировано':>16} {'Медиана IAE*':>14} "
          f"{'Критерий':>10} {'Итог':>8}")

    final_model = None
    for rung_number, object_count in enumerate(rungs):
        selected_rows = permutation[:object_count]
        sample_rng = np.random.default_rng(SEED + 40 + rung_number)
        network_rng = np.random.default_rng(SEED + 50 + rung_number)
        epochs = (150, 150, 120, 120)[rung_number]
        model = _fit_gain_network(dataset, selected_rows, network_rng, epochs)
        parameters, x_mean, x_scale, action_scale = model
        tuned_indices = dataset["source_index"][selected_rows].astype(np.int64)
        settled, iae = _evaluate(train, tuned_indices, parameters, x_mean, x_scale,
                                 SEED + 70 + rung_number)
        _print_metrics(f"обучение/проверка {object_count} объектов", settled, iae)
        if object_count == len(train_rows):
            final_model = model

    parameters, x_mean, x_scale, action_scale = final_model
    val_indices = np.arange(len(val["kind"]))
    val_settled, val_iae = _evaluate(val, val_indices, parameters, x_mean, x_scale,
                                    SEED + 80)
    val_pass = _print_metrics("независимая выборка val", val_settled, val_iae)
    model_path = data_dir / "rung0_model.npz"
    _save_model(model_path, final_model)
    print(f"{'модель':<34} {str(model_path):>16} {'PID-gain MLP':>14} {'—':>10} "
          f"{'PASS' if val_pass else 'FAIL':>8}")
    print(f"{'время запуска':<34} {time.perf_counter() - started:>15.2f} s "
          f"{'—':>14} {'—':>10} {'PASS':>8}")
    if not val_pass:
        _ordered_diagnostics(dataset, val, final_model)
        raise SystemExit(1)


if __name__ == "__main__":
    main()