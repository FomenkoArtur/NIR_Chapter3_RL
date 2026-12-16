"""One final evaluation on a new, untouched test-3 family split."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from step2_family import KINDS, SEED, _indices, find_common_pid, sample_family
from step3_data import _load_train
from step5_adapt import _load_encoder, _load_policy
from step5b_switch import _tune_val_cma
from step8_final import (_aggregate, _cold_start_object_report, _simulate,
                         SCENARIOS, TIME_SECONDS)


TEST3_SEED = SEED + 31_260_614


def _ensure_test3(data_dir):
    path = data_dir / "test-3.npz"
    if path.exists():
        split = _load_train(path)
        if "teacher_pid" in split:
            return split
    split = sample_family(np.random.default_rng(TEST3_SEED), 500)
    indices = np.arange(len(split["kind"]))
    gains, settled, iae = _tune_val_cma(
        split, indices, seed=TEST3_SEED + 1)
    split["teacher_pid"] = gains.astype(np.float32)
    split["teacher_pid_cma_stable"] = settled
    split["teacher_pid_cma_iae"] = iae.astype(np.float32)
    np.savez_compressed(path, **split)
    return split


def _overall(all_results, all_outcomes):
    overall = {}
    for controller, results in all_results.items():
        rows = [results[scenario] for scenario in SCENARIOS]
        settled = np.concatenate([
            all_outcomes[controller][scenario]["settled"]
            for scenario in SCENARIOS])
        iae = np.concatenate([
            all_outcomes[controller][scenario]["iae"]
            for scenario in SCENARIOS])
        overshoot = np.concatenate([
            all_outcomes[controller][scenario]["overshoot_percent"]
            for scenario in SCENARIOS])
        total = sum(row["objects"] for row in rows)
        overall[controller] = {
            "episodes": int(total),
            "stabilized_count": int(sum(row["stabilized_count"] for row in rows)),
            "stabilized_fraction": float(sum(row["stabilized_count"] for row in rows)
                                          / total),
            "median_iae_stabilized": (float(np.median(iae[settled]))
                                       if settled.any() else None),
            "median_overshoot_percent_stabilized": (
                float(np.median(overshoot[settled])) if settled.any() else None),
        }
    return overall


def _common_iae(objects, cnn, pid):
    common = cnn["settled"] & pid["settled"]
    result = {"common_stabilized_count": int(common.sum()), "by_kind": {}}
    for kind in KINDS:
        selected = common & (objects["kind"] == kind)
        cnn_iae = (float(np.median(cnn["iae"][selected])) if selected.any() else None)
        pid_iae = (float(np.median(pid["iae"][selected])) if selected.any() else None)
        result["by_kind"][kind] = {
            "count": int(selected.sum()), "cnn_median_iae": cnn_iae,
            "retuned_pid_median_iae": pid_iae,
            "cnn_to_pid_ratio": cnn_iae / pid_iae if cnn_iae and pid_iae else None,
        }
    cnn_iae = float(np.median(cnn["iae"][common])) if common.any() else None
    pid_iae = float(np.median(pid["iae"][common])) if common.any() else None
    result["all_types"] = {
        "cnn_median_iae": cnn_iae, "retuned_pid_median_iae": pid_iae,
        "cnn_to_pid_ratio": cnn_iae / pid_iae if cnn_iae and pid_iae else None,
    }
    return result


def _save_plot(path, objects, all_results, all_traces, examples,
               switch_limitation, version_rows):
    colors = {"fixed_pid": "#d95f02", "retuned_pid": "#1b9e77",
              "cnn": "#7570b3"}
    labels = {"fixed_pid": "Fixed PID", "retuned_pid": "Retuned PID",
              "cnn": "Selected CNN"}
    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    axis = axes[0, 0]
    positions = np.arange(len(KINDS))
    width = 0.24
    for number, controller in enumerate(("fixed_pid", "retuned_pid", "cnn")):
        values = [np.mean([all_results[controller][scenario]["stabilized_by_kind"][kind]
                           ["fraction"] for scenario in SCENARIOS])
                  for kind in KINDS]
        axis.bar(positions + (number - 1) * width, values, width,
                 color=colors[controller], label=labels[controller])
    axis.set_xticks(positions, KINDS)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Stabilization fraction")
    axis.set_title("Test-3 stabilization by plant type")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8)

    for axis, kind, example in zip((axes[0, 1], axes[1, 0], axes[1, 1]),
                                   KINDS, examples[:3]):
        for controller in ("fixed_pid", "retuned_pid", "cnn"):
            axis.plot(TIME_SECONDS, all_traces[controller][example],
                      color=colors[controller], linewidth=1.0,
                      label=labels[controller])
        axis.axhline(1.0, color="black", linewidth=0.8)
        axis.axhspan(0.95, 1.05, color="grey", alpha=0.12)
        axis.set_title(f"{kind} example, object {example}")
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("y")
        axis.grid(alpha=0.2)
        if kind == KINDS[0]:
            axis.legend(fontsize=8)

    figure.suptitle("Final test-3 evaluation — switching remains a known limitation",
                    fontsize=14)
    figure.text(0.5, 0.005,
                f"Switching reference (validation only): network "
                f"{switch_limitation.get('cnn_return_fraction', 0):.1%}, oracle "
                f"{switch_limitation.get('oracle_return_fraction', 0):.1%}. "
                f"Test versions: test={version_rows['test']['cnn_fraction']:.1%}, "
                f"test-2={version_rows['test-2']['cnn_fraction']:.1%}, "
                f"test-3={version_rows['test-3']['cnn_fraction']:.1%}.",
                ha="center", fontsize=9)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    ideal_dir = Path(__file__).resolve().parent
    data_dir, results_dir = ideal_dir / "data", ideal_dir / "results"
    results_dir.mkdir(exist_ok=True)
    selection = json.loads((data_dir / "step6c_selection.json").read_text(
        encoding="utf-8"))
    if selection["model"] not in ("mixed_noise", "baseline_fallback"):
        raise ValueError("test-3 requires the validation-selected encoder checkpoint")
    model, scales, target_mean, target_scale = _load_encoder(
        ideal_dir.parent / selection["checkpoint"])
    policy = _load_policy(data_dir)

    train = _load_train(data_dir / "train.npz")
    test3 = _ensure_test3(data_dir)
    indices = np.arange(len(test3["kind"]))
    design_indices = np.concatenate([_indices(train, kind)[:24] for kind in KINDS])
    design = {key: value[design_indices] for key, value in train.items()}
    fixed_pid, fixed_search = find_common_pid(design)
    retuned_pid = test3["teacher_pid"].astype(float)
    controllers = {"fixed_pid": fixed_pid, "retuned_pid": retuned_pid, "cnn": None}
    examples = []
    for kind in KINDS:
        found = np.flatnonzero(test3["kind"] == kind)
        if found.size:
            examples.append(int(found[0]))
    unstable = np.flatnonzero(test3["kind"] == KINDS[0])
    if unstable.size > 1:
        examples.append(int(unstable[1]))
    examples = examples[:4]

    all_results = {name: {} for name in controllers}
    all_outcomes = {name: {} for name in controllers}
    all_traces = {name: {} for name in controllers}
    alpha = float(selection["derivative_alpha"])
    gain_scale = float(selection["gain_scale"])
    identification_tick = int(selection["identification_tick"])
    for scenario in SCENARIOS:
        for name, gains in controllers.items():
            outcome = _simulate(
                test3, indices, gains, name, scenario,
                model=model if name == "cnn" else None,
                input_scales=scales if name == "cnn" else None,
                target_mean=target_mean if name == "cnn" else None,
                target_scale=target_scale if name == "cnn" else None,
                policy=policy if name == "cnn" else None,
                record_indices=examples if scenario == "setpoint_step" else (),
                derivative_alpha=alpha, gain_scale=gain_scale,
                identification_tick=identification_tick)
            all_outcomes[name][scenario] = outcome
            all_results[name][scenario] = _aggregate(test3, indices, outcome)
            if scenario == "setpoint_step":
                all_traces[name] = outcome["traces"]

    overall = _overall(all_results, all_outcomes)
    relative = {
        scenario: all_results["cnn"][scenario]["stabilized_fraction"]
        / all_results["retuned_pid"][scenario]["stabilized_fraction"]
        if all_results["retuned_pid"][scenario]["stabilized_fraction"] else None
        for scenario in SCENARIOS}
    common_iae = {
        scenario: _common_iae(
            test3, all_outcomes["cnn"][scenario],
            all_outcomes["retuned_pid"][scenario])
        for scenario in SCENARIOS}
    cnn_cold = all_outcomes["cnn"]["setpoint_step"]["cold_peak"]
    cold_object = _cold_start_object_report(test3, cnn_cold)
    startup_peak = all_outcomes["cnn"]["setpoint_step"]["startup_peak_300"]

    # Preserve the prior one-time artifacts; the old test split is never reopened.
    final_path = results_dir / "final.json"
    prior_test2 = json.loads(final_path.read_text(encoding="utf-8"))
    if prior_test2.get("split") != "test-2":
        raise ValueError("expected the preserved final.json to describe test-2")
    test2_copy = results_dir / "final_test2.json"
    if not test2_copy.exists():
        shutil.copy2(final_path, test2_copy)
    test2_plot_copy = results_dir / "final_test2.png"
    if (results_dir / "final.png").exists() and not test2_plot_copy.exists():
        shutil.copy2(results_dir / "final.png", test2_plot_copy)
    version1 = json.loads((results_dir / "final_v1.json").read_text(encoding="utf-8"))
    diagnostic_path = results_dir / "step6c_mixed_noise.json"
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    test2_baseline = diagnostic["test2_baseline_diagnostic"]
    switch_limitation = prior_test2.get("switching_limitation_reference", {})

    version_rows = {
        "test": {
            "split": "test", "cnn_checkpoint": "baseline",
            "cnn_fraction": version1["overall_across_three_profiles"]["cnn"]
            ["stabilized_fraction"],
            "retuned_pid_fraction": version1["overall_across_three_profiles"]
            ["retuned_pid"]["stabilized_fraction"],
        },
        "test-2": {
            "split": "test-2", "cnn_checkpoint": prior_test2["selected_cnn_architecture"],
            "cnn_fraction": prior_test2["overall_across_three_profiles"]["cnn"]
            ["stabilized_fraction"],
            "retuned_pid_fraction": prior_test2["overall_across_three_profiles"]
            ["retuned_pid"]["stabilized_fraction"],
            "baseline_checkpoint_diagnostic_fraction":
                test2_baseline["overall_stabilized_fraction"],
            "baseline_diagnostic_only": True,
        },
        "test-3": {
            "split": "test-3", "cnn_checkpoint": selection["model"],
            "cnn_fraction": overall["cnn"]["stabilized_fraction"],
            "retuned_pid_fraction": overall["retuned_pid"]["stabilized_fraction"],
        },
    }

    results = {
        "split": "test-3", "objects": int(len(indices)), "seed": TEST3_SEED,
        "selection_used_test_or_test2": False,
        "retuned_pid_source": "per-object CMA-ES reference; evaluation-only on test-3 parameters",
        "retuned_pid_cmaes_stable_objects": int(
            np.asarray(test3["teacher_pid_cma_stable"], dtype=bool).sum()),
        "selected_cnn_checkpoint": selection["checkpoint"],
        "cnn_derivative_alpha": alpha, "cnn_gain_scale": gain_scale,
        "cnn_identification_tick": identification_tick,
        "fixed_pid_split": "train, balanced 24 objects per kind",
        "fixed_pid_gains": {"Kp": float(fixed_pid[0]), "Ki": float(fixed_pid[1]),
                            "Kd": float(fixed_pid[2])},
        "fixed_pid_search": fixed_search,
        "settling_definition": "absolute tracking error <0.05 over final 10% and peak |y|<20",
        "profiles": {controller: all_results[controller] for controller in controllers},
        "overall_across_three_profiles": overall,
        "cnn_to_retuned_pid_stabilization_ratio_by_profile": relative,
        "relative_85pct_pass_all_clean_profiles": all(
            value is not None and value >= 0.85 for value in relative.values()),
        "common_stabilized_iae": {
            "definition": "sum(abs(r-y))*dt, 3,000 ticks (60 s), clean input",
            "selection": "objects stabilized by both CNN and per-object CMA-ES PID",
            "by_profile_and_kind": common_iae,
        },
        "cold_start": {
            "peak_before_controller_activation": {
                "activation_tick": identification_tick,
                "p95": float(np.quantile(cnn_cold, 0.95)),
                "maximum": float(np.max(cnn_cold)),
                "maximum_object": cold_object,
            },
            "peak_during_first_300_ticks": {
                "p95": float(np.quantile(startup_peak, 0.95)),
                "maximum": float(np.max(startup_peak)),
            },
            "object_234_from_test2_baseline_diagnostic":
                test2_baseline["cold_start_before_tick_300"]["object_234"],
            "similar_test2_objects": test2_baseline[
                "cold_start_before_tick_300"]["top_10_objects"],
        },
        "in_run_switching": {
            "status": "not developed or re-tested on test-3; documented limitation",
            "validation_reference": switch_limitation,
        },
        "validation_robustness_reference": {
            "source": "ideal/results/step6c_mixed_noise.json",
            "relative_85pct_pass_all_factor_scenarios": diagnostic[
                "factorial_relative_85pct_all_scenarios_pass"],
            "factorial_results": diagnostic["factorial_results"],
            "saturation_limit_sweep_val": diagnostic[
                "actuator_saturation_limit_sweep_val"],
            "limitations": diagnostic["limitations"],
        },
        "version_comparison": version_rows,
        "preserved_artifacts": {
            "test_v1_json": "ideal/results/final_v1.json",
            "test_v1_plot": "ideal/results/final_v1.png",
            "test2_json": "ideal/results/final_test2.json",
            "test2_plot": "ideal/results/final_test2.png",
            "test2_baseline_diagnostic": "ideal/results/step6c_mixed_noise.json",
        },
        "artifacts": {"json": "ideal/results/final.json",
                      "plot": "ideal/results/final.png",
                      "test3_data": "ideal/data/test-3.npz"},
        "elapsed_seconds": time.perf_counter() - started,
    }
    final_path.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    _save_plot(results_dir / "final.png", test3, all_results, all_traces,
               examples, switch_limitation, version_rows)

    print("Финальный тест-3 (500 новых объектов, три чистых профиля)")
    print(f"{'Регулятор':<15} {'Стабилизация':>14} {'IAE*':>12} {'Перерег.':>12}")
    for controller in controllers:
        row = overall[controller]
        print(f"{controller:<15} {row['stabilized_fraction']:>13.1%} "
              f"{row['median_iae_stabilized'] or 0:>12.5g} "
              f"{row['median_overshoot_percent_stabilized'] or 0:>11.2f}%")
    print("\nПо профилям: доля CNN/PID и относительный результат")
    for scenario in SCENARIOS:
        cnn_fraction = all_results["cnn"][scenario]["stabilized_fraction"]
        pid_fraction = all_results["retuned_pid"][scenario]["stabilized_fraction"]
        print(f"{scenario:<20} CNN={cnn_fraction:.1%}, PID={pid_fraction:.1%}, "
              f"ratio={relative[scenario]:.3f}x")
    print("\nВерсии по чистому режиму")
    for name, row in version_rows.items():
        print(f"{name:<8} CNN={row['cnn_fraction']:.1%}, "
              f"retuned PID={row['retuned_pid_fraction']:.1%}" +
              (f", baseline diagnostic={row['baseline_checkpoint_diagnostic_fraction']:.1%}"
               if "baseline_checkpoint_diagnostic_fraction" in row else ""))
    print(f"Cold start p95/max before activation="
          f"{np.quantile(cnn_cold, 0.95):.4g}/{np.max(cnn_cold):.4g}; "
          f"within 300 ticks={np.quantile(startup_peak, 0.95):.4g}/"
          f"{np.max(startup_peak):.4g}")
    print(f"JSON/plot saved: {final_path}, {results_dir / 'final.png'}; "
          f"runtime={results['elapsed_seconds']:.1f} s")


if __name__ == "__main__":
    main()