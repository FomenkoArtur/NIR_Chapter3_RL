"""Summarize the consumed one-use B4 Path-2 baseline qualification artifact."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT = ROOT / "diagnostics" / "h4_b4_structural_path2_qualification_20261209.json"
DEFAULT_TUNING = ROOT / "diagnostics" / "h4_b4_structural_robust_pid_tuning_20261209.json"
CLASSES = ("A_lag", "B_delay", "C_two_lag", "D_oscillatory")


def build_summary(result_path=DEFAULT_RESULT, tuning_path=DEFAULT_TUNING):
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    tuning = json.loads(Path(tuning_path).read_text(encoding="utf-8"))
    gate = result["family_gate"]
    matrix = result["cross_tuning_matrix_descriptive_only"]
    return {
        "schema": "h4-b4-path2-qualification-summary-v1",
        "status": result["status"],
        "protocol_sha256": result["protocol_sha256"],
        "qualification_artifact": Path(result_path).as_posix(),
        "robust_tuning_artifact": Path(tuning_path).as_posix(),
        "robust_tuning_sha256": result["robust_tuning_file_sha256"],
        "robust_gains": tuning["gains"],
        "tuning_evaluations": tuning["cma"]["actual_evaluations"],
        "family_gate": {
            "fixed_pid_vs_expert": gate["fixed_pid_vs_retuned_expert"],
            "unified_robust_pid_vs_expert": gate["unified_robust_pid_vs_retuned_expert"],
            "fixed_pid_mean_IAE": gate["fixed_pid_mean_IAE"],
            "robust_pid_mean_IAE": gate["robust_pid_mean_IAE"],
            "retuned_expert_mean_IAE": gate["retuned_expert_mean_IAE"],
            "fixed_pid_divergences": gate["fixed_pid_divergences"],
            "robust_pid_divergences": gate["robust_pid_divergences"],
            "expert_divergences": gate["expert_divergences"],
            "fixed_pid_pass": gate["fixed_pid_pass"],
            "robust_pid_pass": gate["robust_pid_pass"],
            "expert_zero_divergence_pass": gate["expert_no_divergence_pass"],
            "fallback_baseline_qualification_pass": result["summary"]["fallback_baseline_qualification_pass"],
        },
        "descriptive_matrix": {
            target: {
                source: {key: cell[key] for key in (
                    "mean_ratio", "lower_one_sided_95", "status",
                    "source_controller_divergences", "target_expert_divergences")}
                for source, cell in matrix[target].items()
            }
            for target in CLASSES
        },
        "seeds_consumed_once": result["qualification_seed_blocks"],
        "holdout_access": result["access"],
    }


def render_markdown(summary):
    gate = summary["family_gate"]
    fixed = gate["fixed_pid_vs_expert"]
    robust = gate["unified_robust_pid_vs_expert"]
    lines = [
        "# B4 Path-2 one-use baseline qualification result",
        "",
        f"**Result:** `{summary['status']}`. This is the post-hoc author-DRAFT baseline-only fallback; supervisor confirmation is pending.",
        "",
        f"Protocol SHA-256: `{summary['protocol_sha256']}`",
        f"Robust tuning artifact SHA-256: `{summary['robust_tuning_sha256']}`",
        "",
        "## Unified robust PID tuning",
        "",
        f"CMA-ES evaluations: **{summary['tuning_evaluations']} / 1,000**. Frozen gains: `{summary['robust_gains']}`.",
        f"Development mean total IAE: `{summary['family_gate']['robust_pid_mean_IAE']:.4f}`; divergence: `{summary['family_gate']['robust_pid_divergences']}`.",
        "",
        "## Fresh family qualification (60 profile clusters)",
        "",
        "| Controller / expert ratio | Mean IAE | Ratio of means | One-sided 95% LCB | Divergence | Gate |",
        "|---|---:|---:|---:|---:|---|",
        f"| Fixed PID / retuned expert | {gate['fixed_pid_mean_IAE']:.4f} / {gate['retuned_expert_mean_IAE']:.4f} | {fixed['mean_ratio']:.4f} | {fixed['lower_one_sided_95']:.4f} | {gate['fixed_pid_divergences']} / {gate['expert_divergences']} | {'PASS' if gate['fixed_pid_pass'] else 'FAIL'} |",
        f"| Unified robust PID / retuned expert | {gate['robust_pid_mean_IAE']:.4f} / {gate['retuned_expert_mean_IAE']:.4f} | {robust['mean_ratio']:.4f} | {robust['lower_one_sided_95']:.4f} | {gate['robust_pid_divergences']} / {gate['expert_divergences']} | {'PASS' if gate['robust_pid_pass'] else 'FAIL'} |",
        "",
        "The family fallback requires both lower bounds `>=1.5` and zero expert divergence. The fixed-PID gap passes, but the robust PID ratio is below 1: the single unified robust PID has lower mean IAE than the retuned class experts on this fresh synthetic family. Therefore the registered fallback gate is **FAIL**, and the need for a CNN is not established by this study.",
        "",
        "## Descriptive cross-tuning matrix",
        "",
        "Cells report `ratio of means / lower one-sided 95% profile-cluster-bootstrap bound (DESCRIPTIVE_ONLY)`. They do not determine the Path-2 gate.",
        "",
        "| Target ↓ / source → | A | B | C | D |",
        "|---|---:|---:|---:|---:|",
    ]
    for target in CLASSES:
        values = []
        for source in CLASSES:
            cell = summary["descriptive_matrix"][target][source]
            values.append(f"{cell['mean_ratio']:.3f} / {cell['lower_one_sided_95']:.3f}")
        lines.append(f"| {target} | " + " | ".join(values) + " |")
    lines.extend(["", "## Stop decision", "",
                  "- The one-use fallback qualification seed block is consumed; no repeat or profile replacement is allowed.",
                  "- The old cross-tuning FAIL and all three structural design iterations remain unchanged. The post-hoc claim is limited to fixed/robust PID baseline behavior; it does not assert that every class requires its own PID.",
                  "- No CNN sanity/training, Level 1/2 transfer, control/final, `N=300`, or production-weight change was performed.",
                  "- Results are limited to the specified synthetic Level-0 family; physical equipment, CUDA GPU, and supervisor approval remain unverified.", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--tuning", type=Path, default=DEFAULT_TUNING)
    parser.add_argument("--json", type=Path,
                        default=ROOT / "diagnostics" / "h4_b4_structural_path2_summary_20261209.json")
    parser.add_argument("--markdown", type=Path,
                        default=ROOT / "docs" / "H4_B4_PATH2_QUALIFICATION_RESULT.md")
    args = parser.parse_args(argv)
    if args.json.exists() or args.markdown.exists():
        raise FileExistsError("refusing to overwrite one-use B4 Path-2 summary")
    summary = build_summary(args.result, args.tuning)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    args.markdown.write_text(render_markdown(summary), encoding="utf-8", newline="\n")
    print(f"B4 Path-2 summary: {summary['status']}")
    print(f"report: {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())