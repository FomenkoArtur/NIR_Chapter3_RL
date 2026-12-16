"""Сбор возбуждённых траекторий учительских ПИД на объектах train."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from plants import PlantBatch
from step2_family import DT, SEED, tune_individual


STEPS = 3_000
MAX_DELTA_U = 1_000.0
OUTPUT_FIELDS = ("y", "error", "integral", "derivative", "u_prev", "u", "delta_u",
                 "setpoint", "disturbance")


def make_excitations(object_count: int, steps: int, rng: np.random.Generator):
    """Случайные задания, ступенчатые возмущения и начальные пробные импульсы."""
    setpoint = np.zeros((object_count, steps), dtype=np.float32)
    disturbance = np.zeros_like(setpoint)

    for tick in (0, 260, 520, 820, 1_100):
        if tick >= steps:
            continue
        end = steps
        setpoint[:, tick:end] = rng.uniform(0.55, 1.45, (object_count, 1))

    disturbance_levels = np.zeros((object_count, 5), dtype=np.float32)
    for i, tick in enumerate((0, 180, 480, 800, 1_050)):
        if i:
            disturbance_levels[:, i] = rng.uniform(-0.12, 0.12, object_count)
        next_tick = (180, 480, 800, 1_050, steps)[i]
        disturbance[:, tick:min(next_tick, steps)] = disturbance_levels[:, i:i + 1]

    probe_sign = rng.choice(np.array([-1.0, 1.0]), object_count).astype(np.float32)
    probe_end = min(7, steps)
    disturbance[:, 1:probe_end] += 0.12 * probe_sign[:, None]
    return setpoint, disturbance


def _load_train(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _simulate_teacher(objects, indices, gains, rng):
    count = indices.size
    setpoint, disturbance = make_excitations(count, STEPS, rng)
    trajectories = {name: np.zeros((count, STEPS), dtype=np.float32)
                    for name in OUTPUT_FIELDS}
    for kind in ("unstable", "oscillatory", "sign"):
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if not local.size:
            continue
        selected = indices[local]
        plant_kind = "unstable" if kind == "sign" else kind
        kwargs = {
            "kind": plant_kind,
            "K": objects["K"][selected],
            "dt": DT,
            "delay": objects["delay"][selected],
        }
        if plant_kind == "unstable":
            kwargs["T"] = objects["T"][selected]
        else:
            kwargs["omega_n"] = objects["omega_n"][selected]
            kwargs["zeta"] = objects["zeta"][selected]
        plant = PlantBatch(**kwargs)
        kp, ki, kd = gains[local].T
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
            target_u = np.clip(kp * error + ki * integral + kd * derivative, -1e3, 1e3)
            delta_u = np.clip(target_u - previous_u, -MAX_DELTA_U, MAX_DELTA_U)
            u = np.clip(previous_u + delta_u, -1e3, 1e3)
            delta_u = u - previous_u

            trajectories["y"][local, tick] = y
            trajectories["error"][local, tick] = error
            trajectories["integral"][local, tick] = integral
            trajectories["derivative"][local, tick] = derivative
            trajectories["u_prev"][local, tick] = previous_u
            trajectories["u"][local, tick] = u
            trajectories["delta_u"][local, tick] = delta_u
            previous_u = u
            plant.step(u + disturbance[local, tick])

    trajectories["setpoint"] = setpoint
    trajectories["disturbance"] = disturbance
    return trajectories


def main():
    started = time.perf_counter()
    data_dir = Path(__file__).resolve().parent / "data"
    train = _load_train(data_dir / "train.npz")
    object_count = len(train["kind"])

    print(f"Этап 3: подбор учительских ПИД для {object_count} объектов train", flush=True)
    gains, teacher_ok, tuning_iae = tune_individual(train, np.arange(object_count))
    selected = np.flatnonzero(teacher_ok)
    if not selected.size:
        raise SystemExit("FAIL: на train не найдено ни одного стабилизируемого объекта")

    rng = np.random.default_rng(SEED + 3)
    trajectories = _simulate_teacher(train, selected, gains[teacher_ok], rng)
    errors = trajectories["error"]
    final_error = np.abs(errors[:, -1])
    tail = errors[:, int(0.85 * STEPS):]
    teacher_stable = (np.max(np.abs(tail), axis=1) < 0.05)
    finite = all(np.isfinite(values).all() for values in trajectories.values())
    sample_count = int(selected.size * STEPS)

    saved = {name: values for name, values in trajectories.items()}
    saved.update({name: values[selected] for name, values in train.items()})
    saved["source_index"] = selected.astype(np.int32)
    saved["teacher_pid"] = gains[teacher_ok].astype(np.float32)
    saved["teacher_tuning_iae"] = tuning_iae[teacher_ok].astype(np.float32)
    output_path = data_dir / "teacher_train.npz"
    np.savez_compressed(output_path, **saved)

    rows = (
        ("стабилизируемые объекты train", f"{selected.size}/{object_count} ({selected.size / object_count:.1%})",
         "учитель найден"),
        ("число сохранённых тактов", f"{sample_count:,}", "≥ 200,000"),
        ("ошибка учителя в конце: p95", f"{np.quantile(final_error, 0.95):.4f}", "< 0.02"),
        ("доля конечной ошибки < 2%", f"{np.mean(final_error < 0.02):.1%}", "≥ 95%"),
        ("стабильность на возбуждённом хвосте", f"{teacher_stable.mean():.1%}", "≥ 95%"),
        ("NaN/Inf в траекториях", "нет" if finite else "есть", "нет"),
    )
    accuracy_pass = (np.quantile(final_error, 0.95) < 0.02
                     and np.mean(final_error < 0.02) >= 0.95
                     and teacher_stable.mean() >= 0.95)
    data_pass = sample_count >= 200_000 and finite
    print("\nЭтап 3 — данные учителя (только train)")
    print(f"{'Критерий':<43} {'Значение':>25} {'Требование':>14} {'Итог':>8}")
    for name, value, requirement in rows:
        if name == "число сохранённых тактов":
            passed = sample_count >= 200_000
        elif name == "ошибка учителя в конце: p95":
            passed = np.quantile(final_error, 0.95) < 0.02
        elif name == "доля конечной ошибки < 2%":
            passed = np.mean(final_error < 0.02) >= 0.95
        elif name == "стабильность на возбуждённом хвосте":
            passed = teacher_stable.mean() >= 0.95
        elif name == "NaN/Inf в траекториях":
            passed = finite
        else:
            passed = selected.size > 0
        print(f"{name:<43} {value:>25} {requirement:>14} {'PASS' if passed else 'FAIL':>8}")
    print(f"{'файл':<43} {str(output_path):>25} {'saved':>14} {'PASS':>8}")
    print(f"{'медиана IAE учителя (стаб. train)':<43} "
          f"{np.median(tuning_iae[teacher_ok]):>25.5g} {'справочно':>14} {'—':>8}")
    print("\nКонечная ошибка по типам звеньев")
    print(f"{'Тип':<18} {'Объектов':>10} {'p95 |e_end|':>14} {'|e_end| < 2%':>15}")
    for kind in ("unstable", "oscillatory", "sign"):
        kind_rows = train["kind"][selected] == kind
        kind_error = final_error[kind_rows]
        print(f"{kind:<18} {kind_rows.sum():>10} {np.quantile(kind_error, 0.95):>14.4f} "
              f"{np.mean(kind_error < 0.02):>14.1%}")
    print(f"{'время запуска':<43} {time.perf_counter() - started:>24.2f} s {'—':>14} {'PASS':>8}")
    if not accuracy_pass or not data_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()