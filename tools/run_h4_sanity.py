"""Run small H4 learning sanities sequentially, stopping before any main budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch

from h4_experts import load_expert_registry
from h4_sanity import run_level_sanity


def _atomic_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=destination.parent)
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def _read_result(path, expected_level, registry_hash):
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("level") != expected_level or _stop_sanity_ladder(payload):
        raise ValueError(f"required previous level {expected_level} did not pass all sanity gates")
    if payload.get("expert_registry_sha256") != registry_hash:
        raise ValueError("previous sanity result uses a different expert registry")
    if expected_level in (0, 1):
        qualification = payload.get("family_qualification")
        if (not isinstance(qualification, dict) or qualification.get("status") != "PASS"
                or not payload.get("qualification_sha256")):
            raise ValueError("previous FOPDT level lacks a hash-bound passing family qualification")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return payload, digest


def _read_qualification(path, expected_level, registry_hash):
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema") != "h4-fopdt-family-qualification-v1":
        raise ValueError("unsupported family-qualification report")
    if (payload.get("level") != expected_level or payload.get("status") != "PASS"
            or payload.get("defined") is not True):
        raise ValueError(f"level {expected_level} FOPDT family is not qualified")
    if payload.get("expert_registry_sha256") != registry_hash:
        raise ValueError("family qualification uses a different expert registry")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return payload, digest


def _stop_sanity_ladder(result):
    gate_names = ("overfit_one_profile", "family_5_to_10_profiles", "dagger_vs_privileged")
    return result.get("status") != "PASS" or any(
        result.get(name, {}).get("status") != "PASS" for name in gate_names)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, help="existing frozen expert registry JSON")
    parser.add_argument("--output-dir", default="diagnostics/h4_learning_sanity_b1_20261207")
    parser.add_argument("--seed", type=int, default=None,
                        help="optional seed; defaults to a level-specific independent block")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--level", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--qualification", help="baseline-only family qualification JSON for level 0/1")
    parser.add_argument("--level0-result", help="passing level-0 result required before level 1/2")
    parser.add_argument("--level1-result", help="passing level-1 result required before level 2")
    parser.add_argument("--expected-registry-sha256")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is not available")
    registry = load_expert_registry(args.registry, args.expected_registry_sha256)
    root = Path(args.output_dir)
    result_path = root / f"level_{args.level}.json"
    if result_path.exists():
        parser.error(f"refusing to overwrite existing sanity result: {result_path}")
    qualification = None
    qualification_hash = None
    if args.level in (0, 1):
        if not args.qualification:
            parser.error("--qualification is required before FOPDT level sanity")
        qualification, qualification_hash = _read_qualification(
            args.qualification, args.level, registry["registry_sha256"])
    previous_hashes = {}
    if args.level >= 1:
        if not args.level0_result:
            parser.error("--level0-result is required before level 1 or 2")
        _, previous_hashes[0] = _read_result(
            args.level0_result, 0, registry["registry_sha256"])
    if args.level == 2:
        if not args.level1_result:
            parser.error("--level1-result is required before level 2")
        _, previous_hashes[1] = _read_result(
            args.level1_result, 1, registry["registry_sha256"])

    seed = args.seed if args.seed is not None else {0: 64_700_000, 1: 64_800_000, 2: 64_900_000}[args.level]
    result = run_level_sanity(args.level, registry, seed=seed, device=args.device,
                              qualification=qualification)
    result["device"] = args.device
    result["torch_version"] = torch.__version__
    result["qualification_sha256"] = qualification_hash
    result["previous_result_sha256"] = previous_hashes
    path = _atomic_json(root / f"level_{args.level}.json", result)
    print(f"level {args.level}: {result['status']} -> {path}")
    overfit = result["overfit_one_profile"].get("value")
    family = result.get("family_5_to_10_profiles", {})
    dagger = result.get("dagger_vs_privileged", {})
    print(f"  overfit closure={overfit}; family={family.get('value')}; "
          f"DAgger retention={dagger.get('retained_improvement_vs_privileged')}")
    summary = {
        "schema": "h4-learning-sanity-sequential-v2",
        "registry_sha256": registry["registry_sha256"],
        "device": args.device,
        "levels_run": [args.level],
        "sanity_passed_levels": [args.level] if result["status"] == "PASS" else [],
        "status": "PASS" if result["status"] == "PASS" else "STOPPED_BEFORE_NEXT_LEVEL",
        "result": result,
        "main_training_started": False,
        "control_final_accessed": False,
    }
    summary_path = _atomic_json(root / "summary.json", summary)
    print(f"level summary: {summary['status']} -> {summary_path}")
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())