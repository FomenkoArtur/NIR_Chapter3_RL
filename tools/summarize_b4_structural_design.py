"""Summarize the three preregistered B4 baseline-only design screens."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = [
    ROOT / "diagnostics" / f"h4_b4_structural_design_iteration{index}_20261209.json"
    for index in (1, 2, 3)
]
CLASS_NAMES = ("A_lag", "B_delay", "C_two_lag", "D_oscillatory")


def summarize(paths):
    iterations = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    if [item["iteration"] for item in iterations] != [1, 2, 3]:
        raise ValueError("exactly iterations 1, 2, and 3 must be provided in order")
    matrix = {}
    for item in iterations:
        rows = []
        for target in CLASS_NAMES:
            for source in CLASS_NAMES:
                cell = item["matrix"][target][source]
                if source == target:
                    continue
                rows.append({
                    "source": source,
                    "target": target,
                    "mean_ratio": cell["mean_ratio"],
                    "lower_one_sided_95": cell["lower_one_sided_95"],
                    "status": cell["status"],
                    "source_divergences": cell["source_controller_divergences"],
                    "expert_divergences": cell["target_expert_divergences"],
                })
        matrix[str(item["iteration"])] = rows
    return {
        "schema": "h4-b4-structural-design-summary-v1",
        "status": "THREE_DESIGN_ITERATIONS_CROSS_TUNING_FAIL",
        "iterations": [{
            "iteration": item["iteration"],
            "ranges": item["ranges"],
            "range_sha256": item["range_sha256"],
            "off_diagonal_pass_count": item["off_diagonal_pass_count"],
            "off_diagonal_fail_count": item["off_diagonal_fail_count"],
            "cross_tuning_pass": item["cross_tuning_pass"],
            "expert_gains": item["expert_gains"],
            "feature_coverage": item["target_feature_coverage"],
            "source_sha256": item["code_sha256"],
        } for item in iterations],
        "off_diagonal_matrix": matrix,
        "qualification_opened": False,
        "learner_control_final_level2_n300_opened": False,
        "path_2_required": True,
    }


def render_markdown(summary):
    lines = [
        "# B4 structural family design screens",
        "",
        "**Status:** three baseline-only design iterations completed; all failed the 12-cell off-diagonal gate. The one-use qualification block remains sealed.",
        "",
        "The original B4 cross-tuning FAIL remains historical. This report does not inspect learner, control/final, Level-1/2 transfer, or N=300 outcomes.",
        "",
        "## Iteration-level outcome",
        "",
        "| Iteration | Passed off-diagonal cells | Failed cells | Family / range hash |",
        "|---:|---:|---:|---|",
    ]
    for item in summary["iterations"]:
        lines.append(f"| {item['iteration']} | {item['off_diagonal_pass_count']}/12 | {item['off_diagonal_fail_count']}/12 | `{item['range_sha256']}` |")
    lines.extend(["", "## Directed cross-tuning matrices", "",
                  "Each cell reports `ratio of mean IAE / one-sided 95% profile-cluster-bootstrap lower bound (status)`. Diagonal references are omitted from this gate table.", ""])
    for iteration, rows in summary["off_diagonal_matrix"].items():
        lines.extend([f"### Iteration {iteration}", "", "| Source → target | Ratio | Lower 95% | Status | Divergences source/expert |", "|---|---:|---:|---|---:|"])
        for row in rows:
            lines.append(f"| {row['source']} → {row['target']} | {row['mean_ratio']:.3f} | {row['lower_one_sided_95']:.3f} | {row['status']} | {row['source_divergences']}/{row['expert_divergences']} |")
        lines.append("")
        acd = [row for row in rows if row["source"] != "B_delay" and row["target"] != "B_delay"]
        lines.extend(["A/C/D submatrix:", "", "| Source → target | Ratio | Lower 95% | Status |", "|---|---:|---:|---|"])
        for row in acd:
            lines.append(f"| {row['source']} → {row['target']} | {row['mean_ratio']:.3f} | {row['lower_one_sided_95']:.3f} | {row['status']} |")
        lines.append("")
    lines.extend(["## Interpretation and next gate", "",
                  "- The predeclared structural criterion did not pass in any iteration; do not open the original cross-tuning qualification as a PASS candidate.",
                  "- This does not show that a CNN fails; no CNN result was used or evaluated.",
                  "- Per Amendment 6, the next permitted action is a separate post-hoc Amendment 7. It changes the claim to a descriptive cross-tuning matrix plus two baseline-only family gates: fixed PID / retuned expert and unified CMA-ES robust PID / retuned expert, each with a one-sided 95% lower ratio-of-means bound `>=1.5` and zero expert divergence.",
                  "- The robust PID must be tuned only on development profiles, with a maximum of 1,000 CMA-ES objective evaluations. Publish and hash Amendment 7 before tuning or opening the reserved qualification seed block.", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs=3, default=DEFAULT_INPUTS)
    parser.add_argument("--json", type=Path,
                        default=ROOT / "diagnostics" / "h4_b4_structural_design_summary_20261209.json")
    parser.add_argument("--markdown", type=Path,
                        default=ROOT / "docs" / "H4_B4_STRUCTURAL_DESIGN_RESULTS.md")
    args = parser.parse_args(argv)
    if args.json.exists() or args.markdown.exists():
        raise FileExistsError("refusing to overwrite B4 structural design summary")
    result = summarize(args.inputs)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    args.markdown.write_text(render_markdown(result), encoding="utf-8", newline="\n")
    print("B4 structural cross-tuning: 0/3 family iterations passed")
    print(f"report: {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())