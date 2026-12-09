"""Audit the already-used B4 cross-tuning qualification without new rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plant_reduced_b4 as B4
from h4_b4_experts import FROZEN_RANGES
from h4_b4_rollouts import _profile_hash, sample_b4_profiles

DEFAULT_QUALIFICATION = ROOT / "diagnostics" / "h4_b4_family_qualification_B4_20261209_run1.json"
DEFAULT_REGISTRY = ROOT / "diagnostics" / "h4_b4_expert_registry.json"


def _rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def spearman_r(x, y):
    """Return descriptive Spearman correlation, without a significance claim."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.ptp(x[mask]) == 0.0 or np.ptp(y[mask]) == 0.0:
        return None
    return float(np.corrcoef(_rankdata(x[mask]), _rankdata(y[mask]))[0, 1])


def _profile_features(params, class_id):
    class_ids = np.asarray(params["class_id"])
    mask = class_ids == class_id
    if class_ids.ndim != 2 or not np.all(mask.sum(axis=1) == 2):
        raise ValueError("each reconstructed qualification profile must have two channels per class")

    def selected(name):
        return np.asarray(params[name])[mask].reshape(class_ids.shape[0], 2)

    if class_id in (0, 1):
        return {"theta_over_T": selected("theta") / selected("T"),
                "theta": selected("theta"), "T": selected("T")}
    if class_id == 2:
        return {"T2_over_T1": selected("T2") / selected("T1"),
                "theta_over_T1": selected("theta") / selected("T1"),
                "theta": selected("theta"), "T1": selected("T1")}
    return {"zeta": selected("zeta"), "theta": selected("theta"),
            "wn": selected("wn")}


def _coverage(values):
    values = np.asarray(values, dtype=float)
    return {"n_channels": int(values.size), "min": float(values.min()),
            "q05": float(np.quantile(values, 0.05)), "q25": float(np.quantile(values, 0.25)),
            "median": float(np.median(values)), "q75": float(np.quantile(values, 0.75)),
            "q95": float(np.quantile(values, 0.95)), "max": float(values.max())}


def _reconstruct_cross_profiles(report):
    seed = int(report["seed_allocation"]["cross_profile_seed_start"])
    count = int(report["seed_allocation"]["cross_profiles_per_target_class"])
    expected_order = list(report["seed_allocation"]["scenario_order"])
    if expected_order != ["S1", "S2", "S3", "S4", "S5"]:
        raise RuntimeError("unexpected scenario order in historical qualification")
    result = {}
    for class_id, class_name in enumerate(B4.CLASS_NAMES):
        params = sample_b4_profiles(seed + class_id * count, count, level=0)
        expected = report["class_cross_tuning"][class_name][class_name]["cross_profile_ids"]
        actual = [_profile_hash(params, index) for index in range(count)]
        if actual != expected:
            raise RuntimeError(f"historical cross-profile fingerprints do not reconstruct for {class_name}")
        result[class_name] = params
    return result


def audit(qualification_path=DEFAULT_QUALIFICATION, registry_path=DEFAULT_REGISTRY):
    qualification_path, registry_path = Path(qualification_path), Path(registry_path)
    report = json.loads(qualification_path.read_text(encoding="utf-8"))
    registry_bytes = registry_path.read_bytes()
    registry = json.loads(registry_bytes)
    if hashlib.sha256(registry_bytes).hexdigest() != report["expert_registry_file_sha256"]:
        raise RuntimeError("expert registry file hash differs from qualification provenance")
    if registry["registry_sha256"] != report["expert_registry_sha256"]:
        raise RuntimeError("expert registry canonical hash differs from qualification provenance")
    profiles = _reconstruct_cross_profiles(report)
    matrix, coverage, failed = {}, {}, {}

    for class_id, target_name in enumerate(B4.CLASS_NAMES):
        params = profiles[target_name]
        features = _profile_features(params, class_id)
        coverage[target_name] = {name: _coverage(values.reshape(-1))
                                 for name, values in features.items()}
        matrix[target_name] = {}
        for source_name in B4.CLASS_NAMES:
            cell = report["class_cross_tuning"][target_name][source_name]
            item = {
                "source_class": source_name,
                "target_class": target_name,
                "mean_ratio_of_means": float(cell["mean_ratio"]),
                "lower_one_sided_95": float(cell["lower_one_sided_95"]),
                "status": cell["cross_tuning_status"],
                "profiles": int(cell["profiles"]),
                "source_controller_divergences": int(cell["diverged_profiles"]),
                "expert_divergences": int(cell["target_expert_diverged_profiles"]),
                "profile_iae": cell["cross_profile_IAE"],
                "expert_profile_iae": cell["matched_expert_profile_IAE"],
            }
            matrix[target_name][source_name] = item
            if item["status"] == "FAIL":
                ratios = np.asarray(item["profile_iae"]) / np.asarray(item["expert_profile_iae"])
                failed[f"{source_name}->{target_name}"] = {
                    key: {"spearman_r": spearman_r(values.mean(axis=1), ratios),
                          "feature_coverage": _coverage(values)}
                    for key, values in features.items()
                }

    return {
        "schema": "h4-b4-cross-tuning-diagnosis-v1",
        "status": "HISTORICAL_DIAGNOSTIC_ONLY",
        "qualification_file": qualification_path.as_posix(),
        "qualification_sha256": hashlib.sha256(qualification_path.read_bytes()).hexdigest(),
        "expert_registry_sha256": registry["registry_sha256"],
        "profile_fingerprints_reconstructed_exactly": True,
        "matrix": matrix,
        "expert_gains": registry["class_specialists"],
        "qualification_parameter_ranges": FROZEN_RANGES,
        "class_dimensionless_coverage": coverage,
        "failed_cell_descriptive_correlations": failed,
        "interpretation": [
            "This audit reuses only the historical qualification artifact and reconstructs its profiles for feature diagnostics; it launches no new rollout.",
            "Spearman correlations are descriptive with 40 profile clusters and do not establish causal parameter effects.",
            "The earlier qualification generated profiles with target starts separated by 40 seeds. Do not treat these historical outcomes as design or qualification data for a new family.",
        ],
        "access": {"learner": False, "control": False, "final": False,
                   "level_1_or_2": False, "n300": False},
    }


def render_markdown(result):
    lines = [
        "# B4 historical cross-tuning diagnosis",
        "",
        "**Status:** historical baseline-only diagnostic; no new rollout, learner, or holdout access.",
        "",
        f"Qualification SHA-256: `{result['qualification_sha256']}`",
        f"Expert-registry SHA-256: `{result['expert_registry_sha256']}`",
        "",
        "## Class-specialist gains",
        "",
        "| Class | `kp` | `ki` | `kd` |",
        "|---|---:|---:|---:|",
    ]
    for name, gains in result["expert_gains"].items():
        lines.append(f"| {name} | {gains['kp']:.6g} | {gains['ki']:.6g} | {gains['kd']:.6g} |")
    lines.extend(["", "## All directed cross-tuning cells", "",
                  "Values are ratio-of-means point estimates and one-sided 95% profile-cluster-bootstrap lower bounds. Diagonal entries are references, not gates.",
                  "", "| Target ↓ / source → | A | B | C | D |", "|---|---:|---:|---:|---:|"])
    for target in B4.CLASS_NAMES:
        values = []
        for source in B4.CLASS_NAMES:
            cell = result["matrix"][target][source]
            values.append(f"{cell['mean_ratio_of_means']:.3f} / {cell['lower_one_sided_95']:.3f} ({cell['status']})")
        lines.append(f"| {target} | " + " | ".join(values) + " |")
    lines.extend(["", "## Qualification parameter coverage", "",
                  "These ranges describe the historical failed family and are not the new proposed design ranges.",
                  "", "| Class | Feature | Min | Q05 | Median | Q95 | Max |", "|---|---|---:|---:|---:|---:|---:|"])
    for class_name, features in result["class_dimensionless_coverage"].items():
        for feature, values in features.items():
            lines.append(f"| {class_name} | {feature} | {values['min']:.4g} | {values['q05']:.4g} | {values['median']:.4g} | {values['q95']:.4g} | {values['max']:.4g} |")
    lines.extend(["", "## Failed-cell descriptive correlations", "",
                  "Spearman correlations use the per-profile ratio `IAE(source specialist)/IAE(target expert)` and the target profile's mean channel features.", ""])
    for pair, features in result["failed_cell_descriptive_correlations"].items():
        lines.extend([f"### {pair}", "", "| Feature | Spearman `r` | Feature min–max |", "|---|---:|---:|"])
        for feature, item in features.items():
            corr = "NA" if item["spearman_r"] is None else f"{item['spearman_r']:.3f}"
            span = item["feature_coverage"]
            lines.append(f"| {feature} | {corr} | {span['min']:.4g}–{span['max']:.4g} |")
        lines.append("")
    lines.extend(["## Interpretation limits", "",
                  "- The original B4 cross-tuning outcome remains FAIL: `D→A`, `B→C`, `B→D`, and `C→D`; the A/C/D submatrix still contains `D→A` and `C→D` failures.",
                  "- Correlations are descriptive, not causal. The old qualification ranges were not the proposed structural ranges and cannot be reused as new design data.",
                  "- No learner, control/final, Level-1/2 transfer, or N=300 results were accessed.", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", type=Path, default=DEFAULT_QUALIFICATION)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--json", type=Path,
                        default=ROOT / "diagnostics" / "h4_b4_cross_tuning_diagnosis_20261209.json")
    parser.add_argument("--markdown", type=Path,
                        default=ROOT / "docs" / "H4_B4_CROSS_TUNING_DIAGNOSIS.md")
    args = parser.parse_args(argv)
    if args.json.exists() or args.markdown.exists():
        raise FileExistsError("refusing to overwrite historical B4 diagnosis")
    result = audit(args.qualification, args.registry)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    args.markdown.write_text(render_markdown(result), encoding="utf-8", newline="\n")
    print("B4 historical diagnosis: fingerprints reconstructed; four failed cells")
    print(f"report: {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())