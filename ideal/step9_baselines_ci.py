"""Train-only type-wise PID baselines and uncertainty intervals for reporting."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.optimize import differential_evolution

from step2_family import DT, KINDS, SEARCH_STEPS, SEED, _global_objective
from step3_data import _load_train
from step5_adapt import _load_encoder, _load_policy
from step6b_noise import _pid_reference
from step6c_mixed_noise import _simulate_for
from step8_final import SCENARIOS
from step8_report import _common_warmup, _run_from_warmup


BOOTSTRAP_REPEATS = 10_000
BOOTSTRAP_SEED = 20_261_215
PID_SEARCH_SEED = SEED + 9_001
PID_CANDIDATE_SIZE = 200
PID_FIT_VARIANTS = ("n200", "all_train")
WILSON_Z = 1.959963984540054
CONTROLLER_NAMES = ("fixed_pid", "pid_a", "pid_b", "retuned_pid", "cnn")
CONTROLLER_LABELS = {
    "fixed_pid": "Общий PID",
    "pid_a": "PID-A",
    "pid_b": "PID-B",
    "retuned_pid": "Перенастроенный PID",
    "cnn": "CNN",
}


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _maximin_sample(indices, features, count):
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) <= count:
        return indices.copy()
    features = np.asarray(features, dtype=float)
    if features.ndim == 1:
        features = features[:, None]
    spread = np.ptp(features, axis=0)
    varying = spread > 0
    if varying.any():
        scaled = (features[:, varying] - features[:, varying].min(axis=0)) / spread[varying]
        center = scaled.mean(axis=0)
        first = int(np.argmin(np.sum((scaled - center) ** 2, axis=1)))
        min_distance = np.sum((scaled - scaled[first]) ** 2, axis=1)
        selected = [first]
        min_distance[first] = -1.0
        for _ in range(1, count):
            next_index = int(np.argmax(min_distance))
            selected.append(next_index)
            distance = np.sum((scaled - scaled[next_index]) ** 2, axis=1)
            min_distance = np.minimum(min_distance, distance)
            min_distance[selected] = -1.0
        return indices[np.asarray(selected, dtype=np.int64)]
    positions = np.linspace(0, len(indices) - 1, count).round().astype(np.int64)
    return indices[positions]


def _stratified_rows(train, indices, kind, count):
    indices = np.asarray(indices, dtype=np.int64)
    if kind == "sign":
        positive = indices[train["K"][indices] > 0]
        negative = indices[train["K"][indices] < 0]
        per_sign = count // 2
        return np.concatenate((
            _maximin_sample(positive, np.zeros((len(positive), 1)), per_sign),
            _maximin_sample(negative, np.zeros((len(negative), 1)), per_sign)))
    if kind == "unstable":
        features = np.column_stack((np.log(train["K"][indices]),
                                    np.log(train["T"][indices]),
                                    train["delay"][indices] * DT))
    else:
        features = np.column_stack((np.log(train["omega_n"][indices]),
                                    train["zeta"][indices],
                                    train["delay"][indices] * DT))
    return _maximin_sample(indices, features, count)


def _select_train_groups(train):
    full = {}
    small = {}
    for kind in KINDS:
        rows = np.flatnonzero(train["kind"] == kind)
        full[kind] = rows
        small[kind] = _stratified_rows(train, rows, kind, PID_CANDIDATE_SIZE)
        if kind == "sign":
            positive = rows[train["K"][rows] > 0]
            negative = rows[train["K"][rows] < 0]
            full["sign_positive"], full["sign_negative"] = positive, negative
            small["sign_positive"], small["sign_negative"] = positive.copy(), negative.copy()
    expected = {"unstable": 800, "oscillatory": 800, "sign": 400,
                "sign_positive": 200, "sign_negative": 200}
    for group, size in expected.items():
        if len(full[group]) != size:
            raise ValueError(f"expected {size} train objects for {group}, got {len(full[group])}")
        if group in ("sign_positive", "sign_negative"):
            continue
        if len(small[group]) != PID_CANDIDATE_SIZE:
            raise ValueError(f"stratified {group} sample must contain {PID_CANDIDATE_SIZE} objects")
    return {"n200": small, "all_train": full}


def _fit_group_pid(train, fit_indices, train_indices, common_gains,
                  version1_gains=None):
    bounds = [(np.log(0.02), np.log(50.0)),
              (np.log(0.001), np.log(100.0)),
              (np.log(0.0001), np.log(20.0))]
    lower, upper = np.asarray(bounds, dtype=float).T
    candidates = []
    common_gains = np.asarray(common_gains, dtype=float)
    common_polarity = np.sign(common_gains)
    common_log_gains = np.log(np.abs(common_gains))
    version1_gains = (None if version1_gains is None
                      else np.asarray(version1_gains, dtype=float))
    version1_polarity = (None if version1_gains is None
                         else np.sign(version1_gains))
    version1_log_gains = (None if version1_gains is None
                          else np.log(np.abs(version1_gains)))
    version1_candidate_in_bounds = (
        version1_gains is not None
        and np.all(version1_log_gains >= lower)
        and np.all(version1_log_gains <= upper))
    common_score = None
    for polarity_index, polarity in enumerate(itertools.product((-1.0, 1.0), repeat=3)):
        init_rng = np.random.default_rng(PID_SEARCH_SEED + polarity_index)
        initial_population = init_rng.uniform(
            lower, upper, size=(4 * len(bounds), len(bounds)))
        is_common_polarity = np.array_equal(np.asarray(polarity), common_polarity)
        common_in_bounds = bool(np.all(common_log_gains >= lower)
                                and np.all(common_log_gains <= upper))
        if is_common_polarity and common_in_bounds:
            initial_population[0] = common_log_gains
        version1_matches = (version1_gains is not None
                            and np.array_equal(np.asarray(polarity),
                                               version1_polarity))
        if version1_matches and version1_candidate_in_bounds:
            initial_population[1] = version1_log_gains
        fit = differential_evolution(
            _global_objective,
            bounds,
            args=(train, np.asarray(fit_indices, dtype=np.int64), polarity),
            seed=PID_SEARCH_SEED,
            popsize=4,
            maxiter=6,
            polish=False,
            updating="immediate",
            workers=1,
            tol=0.0,
            init=initial_population,
        )
        gains = np.asarray(polarity) * np.exp(fit.x)
        full_train_score = float(_global_objective(
            fit.x, train, np.asarray(train_indices, dtype=np.int64), polarity))
        candidates.append({"score": full_train_score, "fit_score": float(fit.fun),
                           "gains": gains, "source": "differential_evolution"})
        if is_common_polarity and common_in_bounds:
            common_score = float(_global_objective(
                common_log_gains, train,
                np.asarray(train_indices, dtype=np.int64), polarity))
    version1_score = None
    if version1_gains is not None:
        if not version1_candidate_in_bounds:
            raise ValueError("the v1 sign-negative PID must fit a searched polarity and gain bounds")
        version1_score = float(_global_objective(
            version1_log_gains, train, np.asarray(train_indices, dtype=np.int64),
            version1_polarity))
        version1_fit_score = float(_global_objective(
            version1_log_gains, train, np.asarray(fit_indices, dtype=np.int64),
            version1_polarity))
        candidates.append({"score": version1_score,
                           "fit_score": version1_fit_score,
                           "gains": version1_gains.copy(),
                           "source": "version1_reference"})
    if common_score is None:
        raise ValueError("the common PID must fit a searched polarity and gain bounds")
    candidates.append({"score": common_score, "fit_score": common_score,
                       "gains": common_gains.copy(), "source": "common_pid"})
    selected = min(candidates, key=lambda row: row["score"])
    return selected["gains"], {
        "fit_score": selected["fit_score"],
        "full_train_score": selected["score"],
        "common_pid_full_train_score": common_score,
        "version1_reference_full_train_score": version1_score,
        "selected_source": selected["source"],
        "common_pid_in_initial_population": True,
        "version1_reference_in_initial_population": version1_gains is not None,
        "not_worse_than_common_pid_on_full_train": (
            selected["score"] <= common_score + 1e-12),
    }


def _fit_type_baselines(train, common_gains, version1_negative_gains):
    groups = _select_train_groups(train)
    fit_specs = {
        "pid_a": {"unstable": "unstable", "oscillatory": "oscillatory",
                  "sign": "sign"},
        "pid_b": {"unstable": "unstable", "oscillatory": "oscillatory",
                  "sign_positive": "sign_positive", "sign_negative": "sign_negative"},
    }
    fitted_by_variant, metadata, fit_cache = {}, {}, {}
    all_groups = groups["all_train"]
    for variant, variant_groups in groups.items():
        fitted_by_variant[variant] = {}
        metadata[variant] = {}
        for baseline, components in fit_specs.items():
            fitted_by_variant[variant][baseline] = {}
            metadata[variant][baseline] = {}
            for component, group_name in components.items():
                fit_indices = variant_groups[group_name]
                full_indices = all_groups[group_name]
                cache_key = (tuple(int(index) for index in fit_indices),
                             tuple(int(index) for index in full_indices))
                if cache_key not in fit_cache:
                    version1_gains = (version1_negative_gains
                                      if baseline == "pid_b"
                                      and component == "sign_negative" else None)
                    fit_cache[cache_key] = _fit_group_pid(
                        train, fit_indices, full_indices, common_gains,
                        version1_gains)
                gains, fit_info = fit_cache[cache_key]
                fitted_by_variant[variant][baseline][component] = gains
                metadata[variant][baseline][component] = {
                    "fit_objects": int(len(fit_indices)),
                    "full_train_component_objects": int(len(full_indices)),
                    "fit_indices": fit_indices.astype(int).tolist(),
                    "gains_kp_ki_kd": [float(value) for value in gains],
                    **fit_info,
                }
    return fitted_by_variant, metadata


def _gain_arrays(objects, fitted, fixed_gains):
    count = len(objects["kind"])
    pid_a = np.zeros((count, 3), dtype=float)
    pid_b = np.zeros_like(pid_a)
    for kind in KINDS:
        mask = objects["kind"] == kind
        pid_a[mask] = fitted["pid_a"][kind]
        if kind != "sign":
            pid_b[mask] = fitted["pid_b"][kind]
    positive = (objects["kind"] == "sign") & (objects["K"] > 0)
    negative = (objects["kind"] == "sign") & (objects["K"] < 0)
    pid_b[positive] = fitted["pid_b"]["sign_positive"]
    pid_b[negative] = fitted["pid_b"]["sign_negative"]
    return {
        "fixed_pid": np.broadcast_to(np.asarray(fixed_gains, dtype=float),
                                     (count, 3)).copy(),
        "pid_a": pid_a,
        "pid_b": pid_b,
        "retuned_pid": (np.asarray(objects["teacher_pid"], dtype=float).copy()
                        if "teacher_pid" in objects else None),
        "cnn": None,
    }


def _candidate_gain_arrays(objects, fitted_by_variant, fixed_gains,
                           version1_negative_gains=None):
    candidates = {"fixed_pid": _gain_arrays(objects, {
        "pid_a": {kind: fixed_gains for kind in KINDS},
        "pid_b": {"unstable": fixed_gains, "oscillatory": fixed_gains,
                  "sign_positive": fixed_gains, "sign_negative": fixed_gains},
    }, fixed_gains)["fixed_pid"]}
    for variant, fitted in fitted_by_variant.items():
        arrays = _gain_arrays(objects, fitted, fixed_gains)
        candidates[f"pid_a_{variant}"] = arrays["pid_a"]
        candidates[f"pid_b_{variant}"] = arrays["pid_b"]
    if version1_negative_gains is not None:
        gains = np.broadcast_to(np.asarray(fixed_gains, dtype=float),
                                (len(objects["kind"]), 3)).copy()
        negative = ((objects["kind"] == "sign") & (objects["K"] < 0))
        gains[negative] = np.asarray(version1_negative_gains, dtype=float)
        candidates["pid_b_v1_sign_negative"] = gains
    return candidates


def _evaluate_static_candidates(objects, candidates, model, scales,
                                target_mean, target_scale, policy, alpha,
                                gain_scale):
    count = len(objects["kind"])
    outcomes = {
        controller: {
            scenario: {"settled": np.zeros(count, dtype=bool)}
            for scenario in SCENARIOS
        }
        for controller in candidates
    }
    for scenario in SCENARIOS:
        for kind in KINDS:
            rows = np.flatnonzero(objects["kind"] == kind)
            warmup = _common_warmup(objects, rows, kind, scenario)
            for controller, gains in candidates.items():
                result = _run_from_warmup(
                    objects, rows, kind, scenario, warmup, "static_pid", gains,
                    model, scales, target_mean, target_scale, policy, alpha,
                    gain_scale)
                outcomes[controller][scenario]["settled"][rows] = result["settled"]
    return outcomes


def _candidate_rate(objects, outcomes, controller, kind, sign=None):
    mask = objects["kind"] == kind
    if sign is not None:
        mask &= np.sign(objects["K"]) == sign
    if not mask.any():
        return float("nan")
    per_object = np.stack([
        outcomes[controller][scenario]["settled"] for scenario in SCENARIOS
    ], axis=1).mean(axis=1)
    return float(per_object[mask].mean())


def _profile_rates(objects, outcomes, controller, kind, sign=None):
    mask = objects["kind"] == kind
    if sign is not None:
        mask &= np.sign(objects["K"]) == sign
    if not mask.any():
        return {scenario: None for scenario in SCENARIOS}
    return {
        scenario: float(outcomes[controller][scenario]["settled"][mask].mean())
        for scenario in SCENARIOS
    }


def _select_validation_components(objects, outcomes):
    choices = {"pid_a": {}, "pid_b": {}}
    diagnostics = {"candidate_rates": {"pid_a": {}, "pid_b": {}},
                   "selection_split": "val",
                   "selection_metric": "mean stabilization fraction over three profiles",
                   "rollback_events": []}

    def choose(baseline, component, candidate_names, kind, sign=None):
        rates = {name: _candidate_rate(objects, outcomes, name, kind, sign)
                 for name in candidate_names}
        # Ties prefer the full-train fit, then the 200-object fit, then common PID.
        priority = {"all_train": 2, "n200": 1, "fixed_pid": 0}
        all_zero = all(not np.isfinite(rate) or rate <= 0.0
                       for rate in rates.values())
        if (all_zero and baseline == "pid_b" and component == "sign_negative"
                and "pid_b_v1_sign_negative" in candidate_names):
            selected = "pid_b_v1_sign_negative"
            diagnostics["rollback_events"].append({
                "component": "pid_b/sign_negative",
                "trigger": "all validation candidates scored 0",
                "restored_candidate": "version1_reference",
            })
        else:
            selected = max(candidate_names, key=lambda name: (
                rates[name], priority.get(
                    "all_train" if name.endswith("_all_train") else
                    "n200" if name.endswith("_n200") else name, -1)))
        if selected == "fixed_pid":
            choice = "common_pid"
        elif selected == "pid_b_v1_sign_negative":
            choice = "version1_reference"
        else:
            choice = selected.removeprefix(f"{baseline}_")
        choices[baseline][component] = choice
        diagnostics["candidate_rates"][baseline][component] = {
            name: rates[name] for name in candidate_names
        }
        diagnostics.setdefault("selected", {}).setdefault(baseline, {})[
            component] = choices[baseline][component]

    for baseline in ("pid_a", "pid_b"):
        for kind in ("unstable", "oscillatory"):
            choose(baseline, kind,
                   (f"{baseline}_all_train", f"{baseline}_n200", "fixed_pid"),
                   kind)
    choose("pid_a", "sign",
           ("pid_a_all_train", "pid_a_n200", "fixed_pid"), "sign")
    for sign_name, sign in (("sign_positive", 1.0), ("sign_negative", -1.0)):
        candidate_names = ["pid_b_all_train", "pid_b_n200", "fixed_pid"]
        if sign_name == "sign_negative":
            candidate_names.append("pid_b_v1_sign_negative")
        choose("pid_b", sign_name, tuple(candidate_names), "sign", sign)
    return choices, diagnostics


def _enforce_negative_sign_criterion(train, train_outcomes, val, val_outcomes,
                                     choices, diagnostics, threshold=0.95):
    candidate_names = (
        "pid_b_all_train", "pid_b_n200", "fixed_pid",
        "pid_b_v1_sign_negative")
    candidate_rates = {}
    for candidate in candidate_names:
        candidate_rates[candidate] = {
            "train": _profile_rates(
                train, train_outcomes, candidate, "sign", sign=-1.0),
            "val": _profile_rates(
                val, val_outcomes, candidate, "sign", sign=-1.0),
        }

    def passes(candidate):
        return all(
            rate is not None and rate >= threshold
            for split_rates in candidate_rates[candidate].values()
            for rate in split_rates.values())

    selected = choices["pid_b"]["sign_negative"]
    selected_controller = ("pid_b_v1_sign_negative"
                           if selected == "version1_reference"
                           else "fixed_pid" if selected == "common_pid"
                           else f"pid_b_{selected}")
    rollback = None
    if not passes(selected_controller):
        if passes("pid_b_v1_sign_negative"):
            choices["pid_b"]["sign_negative"] = "version1_reference"
            selected_controller = "pid_b_v1_sign_negative"
            rollback = {
                "trigger": "selected candidate failed the >=95% train/val criterion",
                "restored_candidate": "version1_reference",
            }
        else:
            choices["pid_b"]["sign_negative"] = "version1_reference"
            diagnostics.setdefault("rollback_events", []).append({
                "component": "pid_b/sign_negative",
                "trigger": "no candidate met the >=95% train/val criterion",
                "restored_candidate": "version1_reference",
            })
            diagnostics["negative_sign_criterion"] = {
                "threshold": threshold,
                "candidate_profile_rates": candidate_rates,
                "selected_candidate": "version1_reference",
                "passed": False,
                "rollback": "version1_reference restored; abort before opening test-3",
            }
            diagnostics.setdefault("selected", {}).setdefault("pid_b", {})[
                "sign_negative"] = "version1_reference"
            print(
                "ROLLBACK PID-B/sign_negative -> v1 working candidate; "
                "train/val criterion still fails, so test-3 will not be opened.",
                flush=True)
            raise RuntimeError(
                "PID-B sign_negative failed the >=95% train and val criterion; "
                "restored v1 candidate but will not evaluate test-3")

    if rollback is not None:
        diagnostics.setdefault("rollback_events", []).append({
            "component": "pid_b/sign_negative", **rollback})
    diagnostics["negative_sign_criterion"] = {
        "threshold": threshold,
        "unit": "fraction of negative-K objects stabilized, assessed separately per profile",
        "candidate_profile_rates": candidate_rates,
        "selected_candidate": ("version1_reference"
                               if selected_controller == "pid_b_v1_sign_negative"
                               else selected_controller),
        "passed": passes(selected_controller),
        "rollback": rollback,
    }
    diagnostics.setdefault("selected", {}).setdefault("pid_b", {})[
        "sign_negative"] = choices["pid_b"]["sign_negative"]
    return candidate_rates


def _selected_fits(fitted_by_variant, choices, fixed_gains,
                   version1_negative_gains):
    selected = {"pid_a": {}, "pid_b": {}}
    for baseline in ("pid_a", "pid_b"):
        for component, choice in choices[baseline].items():
            if choice == "common_pid":
                selected[baseline][component] = np.asarray(fixed_gains, dtype=float)
            elif choice == "version1_reference":
                selected[baseline][component] = np.asarray(
                    version1_negative_gains, dtype=float)
            else:
                selected[baseline][component] = fitted_by_variant[choice][baseline][component]
    return selected


def _compose_selected_outcomes(objects, candidate_outcomes, choices, baseline):
    count = len(objects["kind"])
    output = {
        scenario: {"settled": np.zeros(count, dtype=bool)}
        for scenario in SCENARIOS
    }
    for kind in KINDS:
        if baseline == "pid_b" and kind == "sign":
            strata = ((objects["K"] > 0, "sign_positive"),
                      (objects["K"] < 0, "sign_negative"))
            selections = [(mask & (objects["kind"] == kind), component)
                          for mask, component in strata]
        else:
            selections = [(objects["kind"] == kind, kind)]
        for mask, component in selections:
            selected = choices[baseline][component]
            source = ("fixed_pid" if selected == "common_pid"
                      else "pid_b_v1_sign_negative"
                      if selected == "version1_reference"
                      else f"{baseline}_{selected}")
            rows = np.flatnonzero(mask)
            for scenario in SCENARIOS:
                output[scenario]["settled"][rows] = candidate_outcomes[
                    source][scenario]["settled"][rows]
    return output


def _static_baseline_outcomes(objects, candidate_outcomes, choices):
    outcomes = {"fixed_pid": candidate_outcomes["fixed_pid"]}
    for baseline in ("pid_a", "pid_b"):
        outcomes[baseline] = _compose_selected_outcomes(
            objects, candidate_outcomes, choices, baseline)
    return outcomes


def _print_train_val_table(label, objects, outcomes):
    print(f"\n{label}: общее состояние до такта 300; доля по 3 профилям")
    print(f"{'Регулятор':<22} {'Тип':<16} {'Успешно / всего':>17} {'Доля':>9}")
    for controller in ("fixed_pid", "pid_a", "pid_b"):
        for kind in KINDS:
            mask = objects["kind"] == kind
            successes = sum(int(outcomes[controller][scenario]["settled"][mask].sum())
                            for scenario in SCENARIOS)
            total = int(mask.sum() * len(SCENARIOS))
            print(f"{CONTROLLER_LABELS[controller]:<22} {kind:<16} "
                  f"{successes:>7}/{total:<9} {successes / total:>8.1%}")


def _static_summary(objects, outcomes):
    summary = {}
    for controller in ("fixed_pid", "pid_a", "pid_b"):
        summary[controller] = {}
        for kind in KINDS:
            mask = objects["kind"] == kind
            successes = sum(int(outcomes[controller][scenario]["settled"][mask].sum())
                            for scenario in SCENARIOS)
            total = int(mask.sum() * len(SCENARIOS))
            summary[controller][kind] = {
                "settled_episodes": successes,
                "total_episodes": total,
                "fraction": successes / total if total else None,
            }
    return summary


def _evaluate_common_state(objects, gains, model, scales, target_mean,
                           target_scale, policy, alpha, gain_scale):
    count = len(objects["kind"])
    outcomes = {
        controller: {
            scenario: {
                "settled": np.zeros(count, dtype=bool),
                "iae": np.full(count, np.nan, dtype=float),
            }
            for scenario in SCENARIOS
        }
        for controller in CONTROLLER_NAMES
    }
    for scenario in SCENARIOS:
        for kind in KINDS:
            rows = np.flatnonzero(objects["kind"] == kind)
            warmup = _common_warmup(objects, rows, kind, scenario)
            for controller in CONTROLLER_NAMES:
                result = _run_from_warmup(
                    objects, rows, kind, scenario, warmup,
                    "cnn" if controller == "cnn" else "static_pid",
                    gains[controller], model, scales, target_mean,
                    target_scale, policy, alpha, gain_scale)
                outcomes[controller][scenario]["settled"][rows] = result["settled"]
                outcomes[controller][scenario]["iae"][rows] = result["iae"]
    return outcomes


def _object_success(outcome, scenarios=SCENARIOS):
    return np.stack([outcome[scenario]["settled"] for scenario in scenarios],
                    axis=1).mean(axis=1)


def _percentile_ci(samples):
    lower, upper = np.quantile(np.asarray(samples, dtype=float), (0.025, 0.975))
    return [float(lower), float(upper)]


def _bootstrap_mean(values, rng):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"estimate": None, "ci95": None, "n_objects": 0}
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=float)
    batch_size = 512
    for start in range(0, BOOTSTRAP_REPEATS, batch_size):
        size = min(batch_size, BOOTSTRAP_REPEATS - start)
        selected = rng.integers(0, len(values), size=(size, len(values)))
        samples[start:start + size] = values[selected].mean(axis=1)
    return {"estimate": float(values.mean()), "ci95": _percentile_ci(samples),
            "n_objects": int(len(values))}


def _bootstrap_ratio_medians(numerator, denominator, rng):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    valid = (np.isfinite(numerator) & np.isfinite(denominator)
             & (denominator > 0))
    numerator, denominator = numerator[valid], denominator[valid]
    if not numerator.size:
        return {"estimate": None, "ci95": None, "n_common_stabilized_objects": 0}
    estimate = float(np.median(numerator) / np.median(denominator))
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=float)
    batch_size = 256
    for start in range(0, BOOTSTRAP_REPEATS, batch_size):
        size = min(batch_size, BOOTSTRAP_REPEATS - start)
        selected = rng.integers(0, len(numerator), size=(size, len(numerator)))
        numerator_median = np.median(numerator[selected], axis=1)
        denominator_median = np.median(denominator[selected], axis=1)
        samples[start:start + size] = numerator_median / denominator_median
    return {"estimate": estimate, "ci95": _percentile_ci(samples),
            "n_common_stabilized_objects": int(len(numerator))}


def _stabilization_and_differences(objects, outcomes):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    per_controller = {
        controller: _object_success(outcomes[controller])
        for controller in CONTROLLER_NAMES
    }
    by_controller = {}
    for controller, values in per_controller.items():
        by_kind = {}
        for kind in KINDS:
            mask = objects["kind"] == kind
            by_kind[kind] = _bootstrap_mean(values[mask], rng)
            by_kind[kind]["stabilized_episodes"] = int(
                sum(np.sum(outcomes[controller][scenario]["settled"][mask])
                    for scenario in SCENARIOS))
            by_kind[kind]["total_episodes"] = int(mask.sum() * len(SCENARIOS))
        by_controller[controller] = {
            "overall": _bootstrap_mean(values, rng),
            "by_kind": by_kind,
        }
        by_controller[controller]["overall"]["stabilized_episodes"] = int(
            sum(np.sum(outcomes[controller][scenario]["settled"])
                for scenario in SCENARIOS))
        by_controller[controller]["overall"]["total_episodes"] = int(
            len(objects["kind"]) * len(SCENARIOS))

    comparisons = (
        ("cnn_minus_fixed_pid", "cnn", "fixed_pid"),
        ("cnn_minus_pid_a", "cnn", "pid_a"),
        ("cnn_minus_pid_b", "cnn", "pid_b"),
        ("retuned_pid_minus_cnn", "retuned_pid", "cnn"),
    )
    differences = {}
    for label, left, right in comparisons:
        delta = per_controller[left] - per_controller[right]
        by_kind = {}
        for kind in KINDS:
            mask = objects["kind"] == kind
            by_kind[kind] = _bootstrap_mean(delta[mask], rng)
        differences[label] = {
            "left_controller": left,
            "right_controller": right,
            "overall": _bootstrap_mean(delta, rng),
            "by_kind": by_kind,
        }
    return by_controller, differences


def _iae_comparisons(objects, outcomes):
    rows = {}
    for scenario in SCENARIOS:
        scenario_rows = {}
        for kind in KINDS:
            mask = objects["kind"] == kind
            cnn = outcomes["cnn"][scenario]
            pid_a = outcomes["pid_a"][scenario]
            pid_b = outcomes["pid_b"][scenario]
            common_a = mask & cnn["settled"] & pid_a["settled"]
            common_b = mask & cnn["settled"] & pid_b["settled"]
            scenario_rows[kind] = {
                "cnn_vs_pid_a": {
                    "n_common_stabilized_objects": int(common_a.sum()),
                    "cnn_median_iae": (float(np.median(cnn["iae"][common_a]))
                                       if common_a.any() else None),
                    "pid_a_median_iae": (float(np.median(pid_a["iae"][common_a]))
                                          if common_a.any() else None),
                    "cnn_to_pid_a_median_ratio": (
                        float(np.median(cnn["iae"][common_a])
                              / np.median(pid_a["iae"][common_a]))
                        if common_a.any() else None),
                },
                "cnn_vs_pid_b": {
                    "n_common_stabilized_objects": int(common_b.sum()),
                    "cnn_median_iae": (float(np.median(cnn["iae"][common_b]))
                                       if common_b.any() else None),
                    "pid_b_median_iae": (float(np.median(pid_b["iae"][common_b]))
                                          if common_b.any() else None),
                    "cnn_to_pid_b_median_ratio": (
                        float(np.median(cnn["iae"][common_b])
                              / np.median(pid_b["iae"][common_b]))
                        if common_b.any() else None),
                },
            }
        rows[scenario] = scenario_rows
    return rows


def _iae_ratio_bootstrap(objects, outcomes):
    rows = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED + 2)
    for scenario in SCENARIOS:
        scenario_rows = {}
        cnn = outcomes["cnn"][scenario]
        pid = outcomes["retuned_pid"][scenario]
        for kind in KINDS:
            mask = objects["kind"] == kind
            common = mask & cnn["settled"] & pid["settled"]
            scenario_rows[kind] = _bootstrap_ratio_medians(
                cnn["iae"][common], pid["iae"][common], rng)
        rows[scenario] = scenario_rows
    return rows


def _parameter_ranges(train):
    output = {}
    for kind in KINDS:
        selected = train["kind"] == kind
        parameters = {}
        for name, values in (("K", train["K"]), ("T", train["T"]),
                             ("omega_n", train["omega_n"]),
                             ("zeta", train["zeta"])):
            finite = np.asarray(values[selected], dtype=float)
            finite = finite[np.isfinite(finite)]
            parameters[name] = ([float(finite.min()), float(finite.max())]
                                if finite.size else None)
        delays = train["delay"][selected].astype(float) * DT
        parameters["theta_seconds"] = [float(delays.min()), float(delays.max())]
        output[kind] = {"objects": int(selected.sum()), "ranges": parameters}
        if kind == "sign":
            output[kind]["negative_K_fraction"] = float(
                np.mean(train["K"][selected] < 0))
            output[kind]["negative_K_count"] = int(np.sum(train["K"][selected] < 0))
    return output


def _wilson(successes, total):
    successes, total = int(successes), int(total)
    if total <= 0:
        return None
    fraction = successes / total
    z2 = WILSON_Z ** 2
    denominator = 1.0 + z2 / total
    center = (fraction + z2 / (2.0 * total)) / denominator
    half_width = (WILSON_Z * np.sqrt(
        fraction * (1.0 - fraction) / total + z2 / (4.0 * total ** 2))
        / denominator)
    return [float(max(0.0, center - half_width)),
            float(min(1.0, center + half_width))]


def _wilson_row(successes, total=500):
    return {"successes": int(successes), "objects": int(total),
            "fraction": float(successes / total),
            "wilson_95": _wilson(successes, total)}


def _validation_intervals(step6c, ideal_dir, model, scales, target_mean,
                         target_scale, policy):
    factors = step6c["factorial_results"]
    factor_names = {
        "noise_0.5pct": "noise_0.5pct",
        "noise_1pct": "noise_1pct",
        "noise_2pct": "noise_2pct",
        "saturation_limit_1": "saturation_only",
        "slew_only": "slew_only",
    }
    output = {"confidence_level": 0.95, "method": "Wilson score interval",
              "denominator_objects_per_split": 500, "by_split": {}}
    saturation5_valb = None
    for split in ("val", "val-b"):
        split_rows = {}
        for label, factor in factor_names.items():
            result = factors[split][factor]
            split_rows[label] = {
                "retuned_pid": _wilson_row(
                    result["retuned_pid"]["stabilized_count"],
                    result["retuned_pid"]["objects"]),
                "cnn": _wilson_row(
                    result["mixed_noise_cnn"]["stabilized_count"],
                    result["mixed_noise_cnn"]["objects"]),
            }

        if split == "val":
            sweep = step6c["actuator_saturation_limit_sweep_val"]["limits"]["5.0"]
            split_rows["saturation_limit_5"] = {
                "retuned_pid": _wilson_row(
                    sweep["pid"]["stabilized_count"], sweep["pid"]["objects"]),
                "cnn": _wilson_row(
                    sweep["cnn"]["stabilized_count"], sweep["cnn"]["objects"]),
                "source": "saved step6c limit sweep",
            }
        else:
            data_dir = ideal_dir / "data"
            objects = _load_train(data_dir / "val-b.npz")
            references = {"val-b": _pid_reference(data_dir, "val-b", objects)}
            seed_offset = 5_000
            pid = _simulate_for(
                objects, references, "val-b", "pid", model, scales,
                target_mean, target_scale, policy, saturation=True,
                actuator_limit=5.0, alpha=0.90, gain_scale=1.0,
                identification_tick=300, seed_offset=seed_offset)
            cnn = _simulate_for(
                objects, references, "val-b", "cnn", model, scales,
                target_mean, target_scale, policy, saturation=True,
                actuator_limit=5.0, alpha=0.90, gain_scale=1.0,
                identification_tick=300, seed_offset=seed_offset)
            saturation5_valb = {
                "retuned_pid": _wilson_row(int(pid["settled"].sum()), len(objects["kind"])),
                "cnn": _wilson_row(int(cnn["settled"].sum()), len(objects["kind"])),
            }
            split_rows["saturation_limit_5"] = {
                **saturation5_valb,
                "source": "report-only rerun on val-b using saved CMA-ES references; no tuning",
            }
        output["by_split"][split] = split_rows
    return output


def _switch_intervals(results_dir):
    data = _read_json(results_dir / "step5b_preflight_extended.json")
    sources = {"oracle": data["oracle_by_type_pair"],
               "cnn": data["network_by_type_pair"]}
    rows = {}
    for controller, pairs in sources.items():
        for pair in pairs:
            key = f'{pair["source"]}_to_{pair["target"]}'
            count = int(pair["count"])
            successes = int(round(pair["recovered_fraction"] * count))
            rows.setdefault(key, {"source": pair["source"],
                                  "target": pair["target"],
                                  "episodes": count})
            rows[key][controller] = _wilson_row(successes, count)
    return {
        "confidence_level": 0.95,
        "method": "Wilson score interval on saved successful-return counts",
        "source": "step5b_preflight_extended.json; val-b, no test split",
        "note": "Small pair strata (n=55 or 56) make these intervals wide.",
        "by_type_pair": rows,
    }


def _historical_versions(final_result, stabilization):
    table = final_result["final_version_table"]
    output = {}
    for version in ("test", "test-2"):
        row = table[version]
        output[version] = {
            "fixed_pid_fraction": row["fixed_pid_fraction"],
            "retuned_pid_fraction": row["retuned_pid_fraction"],
            "cnn_fraction": row["cnn_fraction"],
            "ci_status": "not_calculated; no per-object saved outcomes; archive not opened",
            "purpose": row["purpose"],
        }
        if version == "test-2":
            output[version]["baseline_checkpoint_diagnostic_fraction"] = row.get(
                "baseline_checkpoint_diagnostic_fraction")
    test3 = {}
    for controller in CONTROLLER_NAMES:
        test3[controller] = stabilization[controller]["overall"]
    output["test-3_common_state"] = {
        "purpose": "new five-controller comparison; every controller activated at tick 300",
        "by_controller": test3,
        "ci_status": "cluster bootstrap included above",
    }
    return output


def _activation_code(step8_path):
    source_lines = step8_path.read_text(encoding="utf-8").splitlines()
    start, end = 127, 134
    snippet = "\n".join(
        f"{line_number}: {source_lines[line_number - 1]}"
        for line_number in range(start, end + 1))
    return {
        "answer": (
            "Оценка выполняется повторно, но PID-коэффициенты после первого определения "
            "на такте 300 фиксируются до конца прогона: обновление ограничено строкой "
            "`fresh = ~initialized`."),
        "source": "ideal/step8_final.py",
        "lines": [start, end],
        "snippet": snippet,
    }


def _print_ci_row(name, row):
    ci = row["ci95"]
    if ci is None:
        print(f"{name:<30} n={row['n_objects']:>3}  нет данных")
    else:
        print(f"{name:<30} {row['estimate']:>7.1%} "
              f"[{ci[0]:.1%}, {ci[1]:.1%}]  n={row['n_objects']}")


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    ideal_dir = Path(__file__).resolve().parent
    data_dir, results_dir = ideal_dir / "data", ideal_dir / "results"

    train = _load_train(data_dir / "train.npz")
    val = _load_train(data_dir / "val.npz")
    final_result = _read_json(results_dir / "final.json")
    if final_result.get("split") != "test-3":
        raise ValueError("final.json is not the saved test-3 result")
    legacy_step9 = _read_json(results_dir / "step9_baselines_ci.json")
    version1_reference = legacy_step9.get("version1_24_object_reference", {})
    version1_fit_metadata = version1_reference.get("fit_metadata", {})
    try:
        version1_negative_gains = np.asarray(
            version1_fit_metadata["components"]["pid_b"]["sign_negative"][
                "gains_kp_ki_kd"], dtype=float)
    except (KeyError, TypeError) as error:
        raise ValueError(
            "saved v1 PID-B sign_negative coefficients are required as the working fallback") from error
    if version1_negative_gains.shape != (3,) or not np.all(version1_negative_gains < 0):
        raise ValueError("v1 sign_negative candidate must contain three negative PID gains")
    selection = _read_json(data_dir / "step6c_selection.json")
    if selection.get("model") != "baseline_fallback":
        raise ValueError("this report expects the already selected baseline fallback")
    checkpoint = data_dir / Path(selection["checkpoint"]).name
    model, scales, target_mean, target_scale = _load_encoder(checkpoint)
    policy = _load_policy(data_dir)
    fixed_record = final_result["fixed_pid_gains"]
    fixed_gains = np.asarray(
        [fixed_record["Kp"], fixed_record["Ki"], fixed_record["Kd"]], dtype=float)

    print("Step 0(a): network parameter/PID update code")
    code = _activation_code(ideal_dir / "step8_final.py")
    print(code["answer"])
    print(code["snippet"])

    parameter_ranges = _parameter_ranges(train)
    print("\nStep 0(b): train parameter bounds")
    print(f"{'Тип':<16} {'K':>20} {'T':>20} {'omega_n':>20} "
          f"{'zeta':>20} {'theta, s':>20} {'K<0':>10}")
    for kind in KINDS:
        ranges = parameter_ranges[kind]["ranges"]
        show = lambda value: ("N/A" if value is None else
                              f"{value[0]:.6g}..{value[1]:.6g}")
        negative = (f"{parameter_ranges[kind]['negative_K_fraction']:.1%}"
                    if kind == "sign" else "—")
        print(f"{kind:<16} {show(ranges['K']):>20} {show(ranges['T']):>20} "
              f"{show(ranges['omega_n']):>20} {show(ranges['zeta']):>20} "
              f"{show(ranges['theta_seconds']):>20} {negative:>10}")

    print("\nFitting type-wise PID baselines on train; variants: stratified n=200 and all train.",
          flush=True)
    fitted_by_variant, fit_metadata = _fit_type_baselines(
        train, fixed_gains, version1_negative_gains)
    if not all(component["not_worse_than_common_pid_on_full_train"]
               for variant in fit_metadata.values()
               for baseline in variant.values()
               for component in baseline.values()):
        raise RuntimeError("a fitted component scored worse than the common PID on train")

    candidate_gains_train = _candidate_gain_arrays(
        train, fitted_by_variant, fixed_gains, version1_negative_gains)
    candidate_gains_val = _candidate_gain_arrays(
        val, fitted_by_variant, fixed_gains, version1_negative_gains)
    alpha = float(selection["derivative_alpha"])
    gain_scale = float(selection["gain_scale"])
    train_candidate_outcomes = _evaluate_static_candidates(
        train, candidate_gains_train, model, scales, target_mean,
        target_scale, policy, alpha, gain_scale)
    val_candidate_outcomes = _evaluate_static_candidates(
        val, candidate_gains_val, model, scales, target_mean,
        target_scale, policy, alpha, gain_scale)
    validation_choices, validation_selection = _select_validation_components(
        val, val_candidate_outcomes)
    negative_sign_rates = _enforce_negative_sign_criterion(
        train, train_candidate_outcomes, val, val_candidate_outcomes,
        validation_choices, validation_selection)
    print("\nPID-B sign_negative: доля объектов K<0 по каждому профилю")
    print(f"{'Кандидат':<30} {'Split':<8} "
          + " ".join(f"{scenario:>20}" for scenario in SCENARIOS))
    for candidate, splits in negative_sign_rates.items():
        for split, rates in splits.items():
            print(f"{candidate:<30} {split:<8} "
                  + " ".join(f"{rates[scenario]:>19.1%}" for scenario in SCENARIOS))
    criterion = validation_selection["negative_sign_criterion"]
    print(f"Выбран: {criterion['selected_candidate']}; критерий train/val "
          f">=95% для каждого профиля: {'PASS' if criterion['passed'] else 'FAIL'}; "
          f"откат: {criterion['rollback'] or 'не потребовался'}")

    selected_fits = _selected_fits(
        fitted_by_variant, validation_choices, fixed_gains,
        version1_negative_gains)
    train_outcomes = _static_baseline_outcomes(
        train, train_candidate_outcomes, validation_choices)
    val_outcomes = _static_baseline_outcomes(
        val, val_candidate_outcomes, validation_choices)
    _print_train_val_table("Train", train, train_outcomes)
    _print_train_val_table("Val", val, val_outcomes)

    # Lock all choices before opening the held-out test-3 split.
    print("\nValidation selection locked; opening saved test-3 for one comparison.",
          flush=True)
    test3 = _load_train(data_dir / "test-3.npz")
    if "teacher_pid" not in test3 or test3["teacher_pid"].shape != (
            len(test3["kind"]), 3):
        raise ValueError("test-3 must already contain its saved per-object PID reference")
    if len(test3["kind"]) != 500:
        raise ValueError("report is defined for the saved 500-object test-3 split")

    gains = _gain_arrays(test3, selected_fits, fixed_gains)
    outcomes = _evaluate_common_state(
        test3, gains, model, scales, target_mean, target_scale, policy,
        alpha, gain_scale)
    stabilization, differences = _stabilization_and_differences(test3, outcomes)
    iae_against_type_pids = _iae_comparisons(test3, outcomes)
    iae_against_retuned = _iae_ratio_bootstrap(test3, outcomes)
    high_baselines = {
        baseline: stabilization[baseline]["overall"]["estimate"]
        for baseline in ("pid_a", "pid_b")
        if stabilization[baseline]["overall"]["estimate"] >= 0.80
    }

    print("\nTest-3, общий запуск на такте 300 из одинакового состояния; "
          "доли по 3 профилям, кластерный bootstrap объектов, 10 000 повторов")
    if high_baselines:
        high_text = ", ".join(
            f"{CONTROLLER_LABELS[name]}={fraction:.1%}"
            for name, fraction in high_baselines.items())
        print(f"ВНИМАНИЕ: type-wise baseline(ы) достигают ≥80%: {high_text}; "
              f"CNN={stabilization['cnn']['overall']['estimate']:.1%}.")
    for controller in CONTROLLER_NAMES:
        _print_ci_row(CONTROLLER_LABELS[controller],
                      stabilization[controller]["overall"])
        for kind in KINDS:
            _print_ci_row(f"  {kind}", stabilization[controller]["by_kind"][kind])

    print("\nПарная разность CNN − PID-B по типам, процентные пункты (95% CI)")
    for kind in KINDS:
        _print_ci_row(kind, differences["cnn_minus_pid_b"]["by_kind"][kind])

    print("\nIAE CNN против PID-A/PID-B: только по типам; общий старт, 54 s")
    print(f"{'Профиль':<20} {'Тип':<15} {'n A':>6} {'CNN/PID-A':>12} "
          f"{'n B':>6} {'CNN/PID-B':>12}")
    for scenario, scenario_rows in iae_against_type_pids.items():
        for kind in KINDS:
            row = scenario_rows[kind]
            against_a, against_b = row["cnn_vs_pid_a"], row["cnn_vs_pid_b"]
            print(f"{scenario:<20} {kind:<15} "
                  f"{against_a['n_common_stabilized_objects']:>6} "
                  f"{against_a['cnn_to_pid_a_median_ratio'] or float('nan'):>12.3f} "
                  f"{against_b['n_common_stabilized_objects']:>6} "
                  f"{against_b['cnn_to_pid_b_median_ratio'] or float('nan'):>12.3f}")

    print("\nIAE CNN / перенастроенный PID; только по типам, bootstrap 95%")
    print(f"{'Профиль':<20} {'Тип':<15} {'Общих':>7} {'Отношение':>12} "
          f"{'95% CI':>23}")
    for scenario, scenario_rows in iae_against_retuned.items():
        for kind, row in scenario_rows.items():
            ci = row["ci95"]
            interval = "n/a" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
            print(f"{scenario:<20} {kind:<15} "
                  f"{row['n_common_stabilized_objects']:>7} "
                  f"{row['estimate'] if row['estimate'] is not None else float('nan'):>12.3f} "
                  f"{interval:>23}")

    val_intervals = _validation_intervals(
        _read_json(results_dir / "step6c_mixed_noise.json"), ideal_dir,
        model, scales, target_mean, target_scale, policy)
    switch_intervals = _switch_intervals(results_dir)
    version2_previous_reference = {
        "version": legacy_step9.get("version"),
        "validation_selection": legacy_step9.get("validation_selection"),
        "train_common_state_stabilization": legacy_step9.get(
            "train_common_state_stabilization"),
        "val_common_state_stabilization": legacy_step9.get(
            "val_common_state_stabilization"),
        "test3_stabilization_cluster_bootstrap": legacy_step9.get(
            "test3_stabilization_cluster_bootstrap"),
        "test3_type_pid_iae": legacy_step9.get("test3_type_pid_iae"),
    }
    output = {
        "version": "2.1",
        "split": "test-3",
        "protocol": {
            "objects": 500,
            "profiles": list(SCENARIOS),
            "controller_activation_tick": 300,
            "controller_activation_time_seconds": 300 * DT,
            "common_initial_state": "same probe/warmup and plant delay state for every controller",
            "settling_definition": "absolute tracking error <0.05 over final 10% and peak |y|<20",
            "iae_definition": "sum(abs(r-y))*dt from tick 300 through tick 2999; 54 s",
            "cluster_unit": "object; the three profiles stay together in each bootstrap draw",
        },
        "step0_network_pid_update": code,
        "train_parameter_ranges": parameter_ranges,
        "pid_baseline_fitting": {
            "training_split": "train only",
            "train_file": "ideal/data/train.npz",
            "seed": PID_SEARCH_SEED,
            "optimizer": "scipy differential_evolution; same bounds, polarity search, population settings, SEARCH_STEPS, and PID score as step2_family.find_common_pid",
            "loss": "-stabilized_fraction + 1e-4 * mean(log1p(IAE)) on stabilized train fitting objects",
            "fit_variants": {
                "n200": "200-object maximin/parameter-stratified fit; sign pooled PID-A has 100 per sign",
                "all_train": "all available train objects: 800/800/400; PID-B sign branches use 200 each",
            },
            "known_information_assumption": "plant type is known; PID-B also knows the sign of K",
            "common_pid_candidate_in_initial_population": True,
            "version1_sign_negative_candidate": {
                "gains_kp_ki_kd": version1_negative_gains.tolist(),
                "included_in_matching_polarity_population": True,
                "source": "version1_24_object_reference.fit_metadata.components.pid_b.sign_negative",
            },
            "full_train_score_not_worse_than_common_pid": True,
            "components_by_fit_variant": fit_metadata,
        },
        "validation_selection": validation_selection,
        "pid_b_sign_negative_train_val_criterion": {
            "threshold": 0.95,
            "unit": "fraction of negative-K objects stabilized, separately per profile",
            "candidate_profile_rates": negative_sign_rates,
            "selected_candidate": validation_selection[
                "negative_sign_criterion"]["selected_candidate"],
            "passed": validation_selection["negative_sign_criterion"]["passed"],
        },
        "train_common_state_stabilization": {
            "protocol": "same warmup/activation and three profiles as test-3; no retuned PID or CNN",
            "by_controller_and_type": _static_summary(train, train_outcomes),
        },
        "val_common_state_stabilization": {
            "protocol": "same warmup/activation and three profiles as test-3; used to select fit size/component fallback",
            "by_controller_and_type": _static_summary(val, val_outcomes),
        },
        "test3_stabilization_cluster_bootstrap": {
            "confidence_level": 0.95,
            "repeats": BOOTSTRAP_REPEATS,
            "seed": BOOTSTRAP_SEED,
            "method": "percentile cluster bootstrap, resampling objects and retaining all three profiles",
            "by_controller": stabilization,
            "paired_differences": differences,
        },
        "test3_type_pid_iae": {
            "selection": "within each profile/type, only objects stabilized by both CNN and the corresponding PID-A or PID-B",
            "by_profile_and_type": iae_against_type_pids,
        },
        "test3_cnn_retuned_pid_iae_ratio_bootstrap": {
            "confidence_level": 0.95,
            "repeats": BOOTSTRAP_REPEATS,
            "seed": BOOTSTRAP_SEED + 2,
            "method": "percentile bootstrap over common-stabilized objects; ratio of medians",
            "by_profile_and_type": iae_against_retuned,
        },
        "historical_versions": _historical_versions(final_result, stabilization),
        "version1_24_object_reference": version1_reference,
        "version2_previous_reference": version2_previous_reference,
        "validation_limitation_wilson_intervals": val_intervals,
        "switch_recovery_wilson_intervals": switch_intervals,
        "high_type_baseline_at_least_80pct": high_baselines,
        "forbidden_test_archives_opened": False,
        "training_or_checkpoint_modification": False,
    }
    output["elapsed_seconds"] = time.perf_counter() - started
    output_path = results_dir / "step9_baselines_ci.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    print("\nSaved: ", output_path.relative_to(ideal_dir.parent))
    print(f"Elapsed: {output['elapsed_seconds']:.1f} s")


if __name__ == "__main__":
    main()