"""Ранняя проверка достижимости P2 и компромисса Ms–IAE на validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from step2_family import DT, KINDS
from step4_rung0 import _predict_gains
from step5_adapt import _load_policy, _robust_teacher_rung, _kwargs_for_kind
from step8_final import SCENARIOS
from plants import PlantBatch

from .baselines import load_individual_reference, load_split
from .evalkit import (BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, DERIVATIVE_ALPHA,
                      PIDRegulator, _cluster_mean_ci, _cluster_quantile_ci,
                      evaluate_profile, summarize_outcomes)
from .run_part2_diagnostics import _cluster_pooled_quantile_ci


ROOT = Path(__file__).resolve().parent
IDEAL_DATA = ROOT.parent / "ideal" / "data"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
SCALES = (0.5, 0.7, 1.0, 1.4, 2.0)
PROFILE_SEED_BASE = 20_261_715
FREQUENCY_GRID = np.linspace(1.0e-5, np.pi, 16_385)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if np.isnan(number):
            return "NaN"
        if np.isposinf(number):
            return "Infinity"
        if np.isneginf(number):
            return "-Infinity"
        return number
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _outcomes(objects: dict, gains: np.ndarray, *, seed_offset=0) -> dict:
    result = {}
    for profile_index, profile in enumerate(SCENARIOS):
        metrics = evaluate_profile(
            PIDRegulator(gains), objects, profile,
            seed=PROFILE_SEED_BASE + profile_index + seed_offset)
        metrics.pop("common_start_signature_by_kind", None)
        metrics.pop("traces", None)
        result[profile] = metrics
    return result


def _maximum_sensitivity(objects: dict, gains: np.ndarray) -> np.ndarray:
    """Вычисляет max |1/(1+PC)| на сетке для точной ZOH-модели."""
    gains = np.asarray(gains, dtype=float)
    result = np.full(len(objects["kind"]), np.nan, dtype=float)
    w = FREQUENCY_GRID[None, :]
    z = np.exp(1j * FREQUENCY_GRID)[None, :]
    z_inv = 1.0 / z
    derivative = ((1.0 - DERIVATIVE_ALPHA) / DT
                  * (1.0 - z_inv) / (1.0 - DERIVATIVE_ALPHA * z_inv))
    integral = DT / (1.0 - z_inv)
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        for start in range(0, len(rows), 32):
            selected = rows[start:start + 32]
            params = {name: values[selected] for name, values in objects.items()
                      if name != "kind"}
            plant = PlantBatch(**_kwargs_for_kind(kind, params))
            delay_phase = np.exp(-1j * w * plant.delay[:, None])
            if plant.order == 1:
                numerator = plant._Bd[:, 0, None]
                denominator = z - plant._Ad[:, 0, 0, None]
                transfer = numerator / denominator * delay_phase
            else:
                a = plant._Ad
                b = plant._Bd
                numerator = ((z - a[:, 1, 1, None]) * b[:, 0, None]
                             + a[:, 0, 1, None] * b[:, 1, None])
                denominator = ((z - a[:, 0, 0, None])
                               * (z - a[:, 1, 1, None])
                               - a[:, 0, 1, None] * a[:, 1, 0, None])
                transfer = numerator / denominator * delay_phase
            local = gains[selected]
            controller = (local[:, 0, None] + local[:, 1, None] * integral
                          + local[:, 2, None] * derivative)
            sensitivity = 1.0 / (1.0 + transfer * controller)
            result[selected] = np.max(np.abs(sensitivity), axis=1)
    return result


def _tradeoff_summary(objects: dict, outcomes: dict,
                      gains: np.ndarray, *, seed: int) -> dict:
    ms = _maximum_sensitivity(objects, gains)
    iae = np.column_stack([outcomes[p]["iae"] for p in SCENARIOS])
    stable = np.column_stack([outcomes[p]["settled"] for p in SCENARIOS])
    result = {}
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        result[kind] = {
            "objects": int(len(rows)),
            "median_ms": float(np.median(ms[rows])),
            "median_ms_ci95": _cluster_quantile_ci(
                ms[rows], 0.5, seed=seed + kind_index),
            "median_iae_stable": (
                float(np.median(iae[rows][stable[rows]]))
                if stable[rows].any() else None),
            "median_iae_stable_ci95": _cluster_pooled_quantile_ci(
                iae[rows], 0.5, seed=seed + 10 + kind_index,
                eligible=stable[rows]) if stable[rows].any() else None,
            "stabilized_fraction": float(stable[rows].mean()),
            "stabilized_ci95": _cluster_mean_ci(
                stable[rows], seed=seed + 20 + kind_index),
        }
    return result


def _cell_ratios(objects: dict, candidate: dict, comparator: dict,
                 *, seed: int) -> dict:
    summary = summarize_outcomes(
        objects, candidate, comparator=comparator, seed=seed)
    return summary["iae_ratio_to_comparator"]


def _robust_candidate(objects: dict, *, max_objects=None):
    if max_objects is None:
        selected = np.arange(len(objects["kind"]), dtype=np.int64)
    else:
        selected = np.concatenate([
            np.flatnonzero(objects["kind"] == kind)[:max_objects]
            for kind in KINDS
        ]).astype(np.int64)
    gains, settled, iae, margins, _ = _robust_teacher_rung(objects, selected)
    return selected, gains, settled, iae, margins


def _write_svg(payload: dict, path: Path) -> None:
    width, height = 1180, 420
    panels = {"unstable": (90, 60), "oscillatory": (465, 60), "sign": (840, 60)}
    colors = {0.5: "#a23b3b", 0.7: "#d17c24", 1.0: "#2d7d46",
              1.4: "#2868a8", 2.0: "#743f91"}
    chunks = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
              f'height="{height}" viewBox="0 0 {width} {height}">',
              '<rect width="100%" height="100%" fill="white"/>',
              '<style>text{font-family:Arial,sans-serif;fill:#222}</style>',
              '<text x="590" y="25" text-anchor="middle" font-size="18">'
              'Компромисс Ms–IAE индивидуального PID</text>',
              '<text x="590" y="43" text-anchor="middle" font-size="11">'
              'Цвет — масштаб усилений; сплошная/пунктир — v2_val/v2_valb; '
              'усы — 95% кластерный CI</text>']
    for kind, (left, top) in panels.items():
        plot_w, plot_h = 280, 280
        right, bottom = left + plot_w, top + plot_h
        data = [payload[split][f"scale_{scale:g}"][kind]
                for split in ("v2_val", "v2_valb") for scale in SCALES]
        x_values = [row["median_ms"] for row in data if row["median_ms"] is not None]
        y_values = [row["median_iae_stable"] for row in data
                    if row["median_iae_stable"] is not None]
        x_lo, x_hi = max(0.0, min(x_values) * 0.9), max(x_values) * 1.08
        y_lo, y_hi = max(0.0, min(y_values) * 0.9), max(y_values) * 1.08
        chunks.extend((
            f'<text x="{left + plot_w / 2}" y="{top - 14}" text-anchor="middle" '
            f'font-size="14">{kind}</text>',
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#444"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#444"/>',
            f'<text x="{left + plot_w / 2}" y="{bottom + 29}" text-anchor="middle" '
            'font-size="11">Медиана Ms</text>',
            f'<text transform="translate({left - 40},{top + plot_h / 2}) rotate(-90)" '
            'text-anchor="middle" font-size="11">Медиана IAE</text>'))
        for split_index, split in enumerate(("v2_val", "v2_valb")):
            points = []
            for scale in SCALES:
                row = payload[split][f"scale_{scale:g}"][kind]
                if row["median_iae_stable"] is None:
                    continue
                x = left + (row["median_ms"] - x_lo) / max(x_hi - x_lo, 1e-12) * plot_w
                y = bottom - (row["median_iae_stable"] - y_lo) / max(y_hi - y_lo, 1e-12) * plot_h
                points.append(f"{x:.2f},{y:.2f}")
                x_ci = row["median_ms_ci95"]
                y_ci = row["median_iae_stable_ci95"]
                x0 = left + (x_ci[0] - x_lo) / max(x_hi - x_lo, 1e-12) * plot_w
                x1 = left + (x_ci[1] - x_lo) / max(x_hi - x_lo, 1e-12) * plot_w
                y0 = bottom - (y_ci[0] - y_lo) / max(y_hi - y_lo, 1e-12) * plot_h
                y1 = bottom - (y_ci[1] - y_lo) / max(y_hi - y_lo, 1e-12) * plot_h
                dash = ' stroke-dasharray="4,3"' if split_index else ""
                color = colors[scale]
                chunks.append(
                    f'<path d="M{x0:.2f},{y:.2f} L{x1:.2f},{y:.2f} '
                    f'M{x:.2f},{y0:.2f} L{x:.2f},{y1:.2f}" stroke="{color}" '
                    f'stroke-width="1"{dash}/>'
                )
                chunks.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{color}"/>'
                )
            if points:
                polyline_dash = 'stroke-dasharray="5,4"' if split_index else ""
                chunks.append(f'<polyline points="{" ".join(points)}" fill="none" '
                              f'stroke="#555" stroke-width="1" '
                              f'{polyline_dash}/>' )
    legend_x = 90
    for scale in SCALES:
        color = colors[scale]
        chunks.append(f'<circle cx="{legend_x}" cy="390" r="4" fill="{color}"/>')
        chunks.append(f'<text x="{legend_x + 8}" y="394" font-size="10">×{scale:g}</text>')
        legend_x += 90
    chunks.extend(['<line x1="600" y1="390" x2="630" y2="390" stroke="#555"/>',
                   '<text x="636" y="394" font-size="10">v2_val</text>',
                   '<line x1="700" y1="390" x2="730" y2="390" stroke="#555" '
                   'stroke-dasharray="5,4"/>',
                   '<text x="736" y="394" font-size="10">v2_valb</text>',
                   '</svg>'])
    path.write_text("\n".join(chunks), encoding="utf-8")


def _run(*, smoke=False) -> dict:
    torch.set_num_threads(2)
    started = time.perf_counter()
    final_paths = (
        RESULTS_DIR / "part_3_pretest.json",
        REPORTS_DIR / "part_3_pretest.md",
        REPORTS_DIR / "part_3_ms_iae_tradeoff.svg",
    )
    if not smoke and any(path.exists() for path in final_paths):
        existing = [str(path) for path in final_paths if path.exists()]
        raise FileExistsError(f"refusing to overwrite existing outputs: {existing}")
    splits = {name: load_split(DATA_DIR / f"{name}.npz")
              for name in ("v2_val", "v2_valb")}
    policy = _load_policy(IDEAL_DATA)
    result = {
        "task": "Part 3 pretest: robust PID realism gate and Ms-IAE tradeoff",
        "splits": list(splits), "profiles": list(SCENARIOS),
        "robust_definition": "ideal.step5_adapt._robust_teacher_rung; +/-10%, +/-25% simultaneous PID-gain corners",
        "individual_tuner": "ideal.step5b_switch._tune_val_cma reference, existing Part 1 settings",
        "bootstrap": {"method": "percentile cluster bootstrap over objects",
                      "repeats": BOOTSTRAP_REPEATS, "seed": BOOTSTRAP_SEED},
        "scales": list(SCALES), "v2_test_opened": False,
        "smoke": bool(smoke), "splits_results": {},
    }
    robust_seconds = 0.0
    for split_index, (name, all_objects) in enumerate(splits.items()):
        objects = all_objects
        if smoke:
            selected_rows = np.concatenate([
                np.flatnonzero(all_objects["kind"] == kind)[:4] for kind in KINDS
            ])
            objects = {key: values[selected_rows] for key, values in all_objects.items()}
        count = len(objects["kind"])
        individual_gains = load_individual_reference(
            DATA_DIR / f"{name}_pid_reference.npz")[0]
        if smoke:
            individual_gains = individual_gains[selected_rows]
        teacher_gains = _predict_gains(objects, np.arange(count), *policy)

        robust_started = time.perf_counter()
        robust_indices, robust_gains, robust_search_stable, robust_search_iae, margins = \
            _robust_candidate(objects)
        robust_elapsed = time.perf_counter() - robust_started
        robust_seconds += robust_elapsed
        if len(robust_indices) != count:
            raise RuntimeError("robust PID candidate count does not match the split")

        candidates = {
            "individual_pid": individual_gains,
            "legacy_teacher": teacher_gains,
            "robust_pid": robust_gains,
        }
        split_result = {
            "objects": count,
            "robust_search_elapsed_seconds": robust_elapsed,
            "robust_search_stabilized_fraction": float(robust_search_stable.mean()),
            "robust_search_stabilized_ci95": _cluster_mean_ci(
                robust_search_stable,
                seed=BOOTSTRAP_SEED + split_index * 100 + 50),
            "robust_gain_margin_fraction": {
                kind: {
                    "median": float(np.median(margins[objects["kind"] == kind])),
                    "ci95": _cluster_quantile_ci(
                        margins[objects["kind"] == kind], 0.5,
                        seed=BOOTSTRAP_SEED + split_index * 100 + kind_index),
                }
                for kind_index, kind in enumerate(KINDS)
            },
            "candidates": {}, "scale_tradeoff": {},
        }
        outcomes_by_candidate = {}
        for controller, gains in candidates.items():
            outcomes_by_candidate[controller] = _outcomes(objects, gains)
        for controller_index, (controller, gains) in enumerate(candidates.items()):
            outcomes = outcomes_by_candidate[controller]
            split_result["candidates"][controller] = {
                "summary": summarize_outcomes(
                    objects, outcomes,
                    comparator=outcomes_by_candidate["individual_pid"],
                    seed=BOOTSTRAP_SEED + split_index * 1000 + controller_index * 20),
                "tradeoff": _tradeoff_summary(
                    objects, outcomes, gains,
                    seed=BOOTSTRAP_SEED + split_index * 1000 + 300),
            }

        for scale_index, scale in enumerate(SCALES):
            scaled = individual_gains * scale
            scale_outcomes = _outcomes(objects, scaled)
            scale_key = f"scale_{scale:g}"
            split_result["scale_tradeoff"][scale_key] = {
                "by_kind": _tradeoff_summary(
                    objects, scale_outcomes, scaled,
                    seed=BOOTSTRAP_SEED + split_index * 1000 + scale_index * 20 + 400),
                "ratios": _cell_ratios(
                    objects, scale_outcomes, outcomes_by_candidate["individual_pid"],
                    seed=BOOTSTRAP_SEED + split_index * 1000 + scale_index * 20 + 500),
            }
        result["splits_results"][name] = split_result

    if smoke:
        estimate = robust_seconds * (500 / 12) * 2
        result["smoke_elapsed_seconds"] = time.perf_counter() - started
        result["estimated_full_robust_search_seconds"] = estimate
        result["estimated_full_run_under_two_hours"] = estimate < 7200
        result["v2_test_opened"] = False
        out_path = RESULTS_DIR / "part_3_pretest_smoke.json"
        out_path.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(json.dumps({
            "smoke_elapsed_seconds": result["smoke_elapsed_seconds"],
            "estimated_full_robust_search_seconds": estimate,
            "estimated_full_run_under_two_hours": result["estimated_full_run_under_two_hours"],
            "result": str(out_path), "v2_test_opened": False,
        }, ensure_ascii=False, indent=2))
        return result

    grid_payload = {}
    ratio_cells = []
    for split_name, split_result in result["splits_results"].items():
        grid_payload[split_name] = {}
        for scale in SCALES:
            scale_key = f"scale_{scale:g}"
            grid_payload[split_name][scale_key] = split_result["scale_tradeoff"][scale_key]["by_kind"]
        for controller, details in split_result["candidates"].items():
            for profile in SCENARIOS:
                for kind in KINDS:
                    cell = details["summary"]["iae_ratio_to_comparator"][profile][kind]
                    ratio_cells.append({
                        "split": split_name, "controller": controller,
                        "profile": profile, "kind": kind,
                        "estimate": cell["estimate"], "ci95": cell["ci95"],
                    })
    best_ratio_by_cell = {}
    for split in splits:
        for profile in SCENARIOS:
            for kind in KINDS:
                cell_rows = [row for row in ratio_cells
                             if row["split"] == split
                             and row["profile"] == profile
                             and row["kind"] == kind
                             and row["controller"] != "individual_pid"]
                best_ratio_by_cell[f"{split}__{profile}__{kind}"] = min(
                    (row["estimate"] for row in cell_rows
                     if row["estimate"] is not None), default=None)
    bad_by_split = {
        split: sum(value is not None and value > 1.30
                   for key, value in best_ratio_by_cell.items()
                   if key.startswith(f"{split}__"))
        for split in splits
    }
    stop_gate = (sum(value is not None and value > 1.30
                     for value in best_ratio_by_cell.values()) >= 5
                 and all(count >= 2 for count in bad_by_split.values()))
    result["ratio_cells"] = ratio_cells
    result["best_ratio_by_profile_kind_across_checked_controllers"] = best_ratio_by_cell
    result["stop_gate"] = {
        "noticeable_over_threshold_cells_by_split": bad_by_split,
        "stop_and_request_human_decision": bool(stop_gate),
        "threshold": 1.30,
        "minimum_failed_cells_total": 5,
        "minimum_failed_cells_each_split": 2,
    }
    result["elapsed_seconds"] = time.perf_counter() - started
    result["v2_test_opened"] = False

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / "part_3_pretest.json"
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite {result_path}")
    result_path.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
                           encoding="utf-8")
    plot_data = {
        name: {key: value["by_kind"] for key, value in split_result["scale_tradeoff"].items()}
        for name, split_result in result["splits_results"].items()
    }
    plot_path = REPORTS_DIR / "part_3_ms_iae_tradeoff.svg"
    _write_svg(plot_data, plot_path)
    _write_report(result, REPORTS_DIR / "part_3_pretest.md")
    print(json.dumps({
        "result": str(result_path),
        "report": str(REPORTS_DIR / "part_3_pretest.md"),
        "plot": str(plot_path),
        "stop_gate": result["stop_gate"],
        "elapsed_seconds": result["elapsed_seconds"],
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2))
    return result


def _write_report(result: dict, path: Path) -> None:
    lines = [
        "# Добавка к Части 3: ранняя проверка P2 и компромисс Ms–IAE", "",
        "## Простыми словами", "",
        "На двух новых validation-выборках сопоставлены индивидуально перенастроенный PID, существующий учитель по истинным параметрам и PID с эмпирическим запасом по возмущению собственных коэффициентов. Для каждой комбинации типа объекта и профиля рассчитано отношение IAE к индивидуальному PID только на эпизодах, стабилизированных обоими регуляторами. Одновременно проверено, насколько этот робастный подбор теряет качество на номинальном объекте. Отдельно построена кривая, показывающая связь частотного показателя Ms и медианного IAE при масштабировании индивидуальных коэффициентов. Интервалы получены повторной выборкой объектов, сохраняя три профиля внутри одного кластера. Это ранняя проверка на validation, а не финальный тест и не доказательство робастности. Запечатанный `v2_test` не загружался.", "",
        "## Протокол", "",
        f"- Данные: `{', '.join(result['splits'])}`; профили: `{', '.join(result['profiles'])}`; `v2_test_opened={str(result['v2_test_opened']).lower()}`.",
        "- Робастный PID: `ideal.step5_adapt._robust_teacher_rung`; углы одновременных возмущений коэффициентов ±10%/±25%; выбор max margin, затем min IAE.",
        f"- Bootstrap: кластерный percentile, {result['bootstrap']['repeats']:,} повторов, seed `{result['bootstrap']['seed']}`.",
        "- `Ms`: точная ZOH-модель с задержкой и PID-фильтром производной `α=0.90`, сетка 16 385 частот. Это частотная диагностическая мера для номинальной модели, не сертификат устойчивости.", "",
        "## Ранний тест P2", "",
        "Отношение — медиана IAE кандидата, делённая на медиану IAE индивидуального PID на общей подвыборке стабилизированных эпизодов. ДИ — 95%-й кластерный bootstrap.",
        "", "| Split | Кандидат | Профиль | Тип | Медианное отношение [95% ДИ] | Общих стабильных эпизодов |",
        "|---|---|---|---|---:|---:|",
    ]
    for row in result["ratio_cells"]:
        if row["ci95"] is None:
            ratio = "н/д"
        else:
            ratio = f"{row['estimate']:.3f} [{row['ci95'][0]:.3f}; {row['ci95'][1]:.3f}]"
        summary = result["splits_results"][row["split"]]["candidates"][row["controller"]]["summary"]
        common = summary["iae_ratio_to_comparator"][row["profile"]][row["kind"]]["n_common_stabilized"]
        lines.append(f"| `{row['split']}` | `{row['controller']}` | `{row['profile']}` | `{row['kind']}` | {ratio} | {common} |")
    gate = result["stop_gate"]
    lines.extend((
        "", "### Решение по заранее заданному критерию", "",
        f"Число ячеек с медианой выше 1.30: `v2_val={gate['noticeable_over_threshold_cells_by_split']['v2_val']}`, `v2_valb={gate['noticeable_over_threshold_cells_by_split']['v2_valb']}`. Остановка с передачей решения человеку: **{'да' if gate['stop_and_request_human_decision'] else 'нет'}**.",
        "", "## Эмпирический запас робастного PID", "",
        "Маржа — максимальный проверенный радиус совместного углового возмущения PID-коэффициентов; это не запас по параметрам объекта.",
        "", "| Split | Тип | Медиана радиуса [95% ДИ] |",
        "|---|---|---:|",
    ))
    for split, split_result in result["splits_results"].items():
        for kind in KINDS:
            row = split_result["robust_gain_margin_fraction"][kind]
            ci = row["ci95"]
            lines.append(f"| `{split}` | `{kind}` | {row['median']:.2f} [{ci[0]:.2f}; {ci[1]:.2f}] |")
    lines.extend((
        "", "## Таблица Ms–IAE по типам и масштабам", "",
        f"График: [`{str((REPORTS_DIR / 'part_3_ms_iae_tradeoff.svg').relative_to(ROOT.parent))}`](part_3_ms_iae_tradeoff.svg). Таблица содержит значения по каждому split и масштабу; интервалы указаны отдельно для Ms и IAE.",
        "", "| Split | Масштаб | Тип | Медиана Ms [95% ДИ] | Медиана IAE среди стабильных [95% ДИ] | Стабилизация [95% ДИ] |",
        "|---|---:|---|---:|---:|---:|",
    ))
    for split, split_result in result["splits_results"].items():
        for scale in SCALES:
            block = split_result["scale_tradeoff"][f"scale_{scale:g}"]["by_kind"]
            for kind in KINDS:
                row = block[kind]
                ms_ci = row["median_ms_ci95"]
                iae_ci = row["median_iae_stable_ci95"]
                stable_ci = row["stabilized_ci95"]
                ms = f"{row['median_ms']:.3f} [{ms_ci[0]:.3f}; {ms_ci[1]:.3f}]"
                iae = ("н/д" if iae_ci is None else
                       f"{row['median_iae_stable']:.3f} [{iae_ci[0]:.3f}; {iae_ci[1]:.3f}]")
                stable = f"{row['stabilized_fraction']:.1%} [{stable_ci[0]:.1%}; {stable_ci[1]:.1%}]"
                lines.append(f"| `{split}` | {scale:g} | `{kind}` | {ms} | {iae} | {stable} |")
    lines.extend((
        "", "## Ограничения и сомнения", "",
        "- Робастный baseline проверяет угловые возмущения PID-коэффициентов, а не возмущения параметров объекта `K,T,ωn,ζ,θ`.",
        "- `Ms` рассчитывается по линейной частотной модели, а IAE — по ограниченной нелинейной симуляции; это сопоставление разных свойств, не критерий выбора одного показателя вместо другого.",
        "- Результаты только на validation-данных; доверительные интервалы не включают неопределённость повторного обучения учителя.",
        "", "## Что дальше", "",
        ("По предварительно зафиксированному правилу P2 в этой постановке недостижим для проверенных кандидатов в заметной части ячеек. Новое обучение учителя остановлено; решение принять провал P2 или запросить отдельную поправку к PREREG остаётся за человеком."
         if gate["stop_and_request_human_decision"] else
         "Раннее условие остановки не сработало. Следующий разрешённый эксперимент — локальная интерполяция меток CMA-ES, полученных только на `v2_train`, с выбором числа соседей исключительно по `v2_val` и `v2_valb` по правилу в `part_3_protocol.md`."),
        "", "## Воспроизводимость", "",
        f"- Seed профилей: base `{PROFILE_SEED_BASE}` с индексом профиля; bootstrap `{BOOTSTRAP_SEED}`; robust helper использует детерминированную сетку без случайного выбора.",
        f"- Время: {result['elapsed_seconds']:.1f} с.",
        "- Созданы: `ideal_v2/run_part3_pretest.py`, `ideal_v2/reports/part_3_protocol.md`, `ideal_v2/reports/part_3_pretest.md`, `ideal_v2/reports/part_3_ms_iae_tradeoff.svg`, `ideal_v2/results/part_3_pretest.json`.",
        "- Команды: `& '.venv\\Scripts\\python.exe' '-m' 'ideal_v2.run_part3_pretest' '--smoke'`; затем при оценке менее 2 часов — `& '.venv\\Scripts\\python.exe' '-m' 'ideal_v2.run_part3_pretest'`.",
        "",
    ))
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    _run(smoke=args.smoke)


if __name__ == "__main__":
    main()