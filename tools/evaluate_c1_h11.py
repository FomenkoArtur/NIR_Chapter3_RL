"""Evaluate the frozen H11 structured-PID candidate once on train profiles."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_evaluation as Evaluation
import c1_g0 as G0
import c1_g1_protocol as G1
import c1_h6_protocol as H6
import c1_h11_protocol as H11
import plant_c1 as Plant
from c1_h11_policy import C1H11PIDPolicy
from c1_h10_policy import C1H10CNN
from c1_h9_policy import C1H9CNN
from c1_policy import C1CNN, C1CNNController
from tools import freeze_c1_h11_eval as Freeze

PROFILE_RESULTS = ROOT / "diagnostics" / "c1_h11_eval_profiles"
RESULT_PATH = Freeze.EVALUATION_RESULT
REPORT_PATH = ROOT / "docs" / "C1_H11_TRAIN_ONLY_EVALUATION.md"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_registry(**fields):
    registry = _read(Freeze.REGISTRY_PATH)
    registry.update(fields)
    registry["updated_utc"] = datetime.now(timezone.utc).isoformat()
    G0.atomic_write_json(Freeze.REGISTRY_PATH, registry)
    return registry


def _load_h11_policy(path, gain_base, gain_upper):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = C1H11PIDPolicy(gain_base, gain_upper)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _load_policy(path, model_type):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = model_type()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _profiles_and_gains(screen):
    indices, params, switches, gains = [], [], [], []
    for profile_index in screen["selected_hard_profiles"]:
        rng = np.random.default_rng(G1.profile_seed(profile_index))
        profile = Plant.sample_profile(rng)
        switch = Plant.sample_switch_profile(rng, profile)
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning"
                    / f"profile_{profile_index:03d}.json")
        row = screen["profiles"][profile_index]
        if (G0.profile_fingerprint(profile) != row["profile_sha256"]
                or G0.profile_fingerprint(switch) != row["switch_sha256"]
                or fit["profile_sha256"] != row["profile_sha256"]
                or fit["switch_sha256"] != row["switch_sha256"]):
            raise ValueError(f"H11 evaluation profile/gain mismatch at {profile_index}")
        indices.append(profile_index)
        params.append(profile)
        switches.append(switch)
        gains.append(fit)
    stack = lambda rows: {key: np.concatenate([row[key] for row in rows], axis=0)
                         for key in rows[0]}
    return (indices, stack(params), stack(switches),
            np.asarray([fit["initial_gains"] for fit in gains], dtype=float),
            np.asarray([fit["switch_gains"] for fit in gains], dtype=float))


def _evaluate_profile(index, profile_id, profiles, switches, initial, target,
                      fixed_gains, policies, noise, manifest_sha256):
    params = {key: value[index:index + 1].copy() for key, value in profiles.items()}
    switch = {key: value[index:index + 1].copy() for key, value in switches.items()}
    noise_batch = noise[index:index + 1]
    row = {"profile_index": int(profile_id), "seed_ids": noise_batch.reshape(-1).tolist(),
           "policies": {}}
    for name, policy in policies.items():
        metrics = Evaluation.evaluate_paired(
            params, switch, fixed_gains, initial[index:index + 1], target[index:index + 1],
            noise_batch, policy=policy)
        if name == "run2_bc":
            row["fixed"], row["profile_tuned"] = metrics["fixed"][0], metrics["profile_tuned"][0]
        row["policies"][name] = metrics["cnn"][0]
    row["manifest_sha256"] = manifest_sha256
    return row


def _evaluate_profiles(indices, profiles, switches, initial, target,
                       fixed_gains, policies, manifest_sha256):
    PROFILE_RESULTS.mkdir(parents=True, exist_ok=True)
    noise = H11.evaluation_noise()
    rows = []
    for local_index, profile_id in enumerate(indices):
        path = PROFILE_RESULTS / f"profile_{local_index:02d}.json"
        seed_ids = noise[local_index].reshape(-1).tolist()
        if path.is_file():
            row = _read(path)
            if row.get("seed_ids") != seed_ids or row.get("manifest_sha256") != manifest_sha256:
                raise ValueError(f"H11 eval row {local_index} seed/protocol mismatch")
            rows.append(row)
            continue
        registry = _read(Freeze.REGISTRY_PATH)
        if registry.get("evaluation_active_profile") is not None:
            raise RuntimeError("H11 evaluation interrupted; do not replay noise")
        _update_registry(evaluation_seed_status="consumed", evaluation_active_profile=local_index)
        row = _evaluate_profile(local_index, profile_id, profiles, switches, initial,
                                target, fixed_gains, policies, noise, manifest_sha256)
        G0.atomic_write_json(path, row, create_only=True)
        _update_registry(evaluation_active_profile=None, profiles_completed=local_index + 1)
        rows.append(row)
    return rows


def _controller_rows(rows, name):
    return [{"primary_iae": row["policies"][name]["primary_iae"],
             "divergence": row["policies"][name]["divergence"],
             "false_action_s4": row["policies"][name]["false_action_s4"]} for row in rows]


def _technical_failure(error):
    result = {"status": "NOT EVALUATED / TECHNICAL FAILURE",
              "error": repr(error), "traceback": traceback.format_exc(),
              "validation_opened": False, "independent_test_opened": False,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    if not RESULT_PATH.exists():
        G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    _update_registry(evaluation_status=result["status"], technical_failure=result,
                     validation_opened=False, independent_test_opened=False)
    return result


def run_evaluation():
    verified = Freeze.verify_evaluation()
    manifest, registry = _read(Freeze.MANIFEST_PATH), _read(Freeze.REGISTRY_PATH)
    if verified.get("candidate_sha256") != _sha256(Freeze.CANDIDATE):
        raise ValueError("H11 candidate hash changed after evaluation freeze")
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    if registry.get("evaluation_attempt_count") != 0:
        raise RuntimeError("H11 train-only evaluation is one-use")
    _update_registry(evaluation_attempt_count=1, evaluation_status="RUNNING",
                     started_utc=datetime.now(timezone.utc).isoformat())
    try:
        screen = _read(Freeze.G1_SCREEN)
        indices, profiles, switches, initial, target = _profiles_and_gains(screen)
        fixed_gains = np.asarray(_read(Freeze.G0_RESULT)["robust_pid_gains"], dtype=float)
        bounds = _read(Freeze.GAIN_BOUNDS)
        gain_base = np.asarray(bounds["gain_base"], dtype=np.float32)
        gain_upper = np.asarray(bounds["gain_upper"], dtype=np.float32)
        policies = {
            "run2_bc": _load_policy(Freeze.G1_RUN2_CHECKPOINT, C1CNN),
            "h5_dagger": _load_policy(Freeze.H5_CHECKPOINT, C1CNN),
            "h6_dagger": _load_policy(Freeze.H6_CHECKPOINT, C1CNN),
            "h7_family_bc": _load_policy(Freeze.H7_BC_CHECKPOINT, C1CNN),
            "h8_dagger": _load_policy(Freeze.H8_CHECKPOINT, C1CNN),
            "h9_dagger": _load_policy(Freeze.H9_CHECKPOINT, C1H9CNN),
            "h10_dagger": _load_policy(Freeze.H10_CHECKPOINT, C1H10CNN),
            "h11_family_bc": _load_h11_policy(Freeze.FAMILY_BC, gain_base, gain_upper),
            "h11_dagger": _load_h11_policy(Freeze.CANDIDATE, gain_base, gain_upper),
        }
        rows = _evaluate_profiles(indices, profiles, switches, initial, target,
                                  fixed_gains, policies, _sha256(Freeze.MANIFEST_PATH))
    except Exception as error:
        return _technical_failure(error)
    fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                   "divergence": row["fixed"]["divergence"],
                   "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
    matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                     "divergence": row["profile_tuned"]["divergence"],
                     "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
    candidate_rows = _controller_rows(rows, "h11_dagger")
    run2_rows = [{"primary_iae": row["policies"]["run2_bc"]["primary_iae"]} for row in rows]
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], candidate_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, candidate_rows)
    paired = H11.paired_iae_improvement(run2_rows, candidate_rows)
    divergence = any(row["divergence"] for row in candidate_rows)
    fa_values = [row["false_action_s4"] for row in candidate_rows]
    max_fa = max(float(value) for value in fa_values) if all(
        value is not None and np.isfinite(float(value)) for value in fa_values) else None
    status = H6.h6_gate_status(overfit, family, divergence, max_fa, paired)
    result = {"status": status, "run_id": "C1-H11-structured-PID-gain-scheduler-run11",
              "train_only": True, "validation_opened": False, "independent_test_opened": False,
              "gates": {"overfit": overfit, "family": family,
                        "paired_iae_improvement_vs_run2_BC": paired,
                        "divergence": divergence, "max_s4_false_action": max_fa},
              "profiles": rows, "evaluation_seed_block": H11.EVALUATION_SEEDS,
              "candidate_checkpoint_sha256": _sha256(Freeze.CANDIDATE),
              "evaluation_manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
              "created_utc": datetime.now(timezone.utc).isoformat()}
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, _report(result), create_only=True)
    _update_registry(evaluation_status="COMPLETED", h11_gate_status=status,
                     result_sha256=_sha256(RESULT_PATH), evaluation_attempt_count=1,
                     validation_opened=False, independent_test_opened=False,
                     completed_utc=datetime.now(timezone.utc).isoformat())
    return result


def _report(result):
    gates = result["gates"]
    lines = [
        "# C1 H11 train-only evaluation",
        "",
        f"**Status:** `{result['status']}`. Validation and independent-test remain sealed.",
        f"Overfit/family closure `{gates['overfit'].get('closure_ratio_of_means')}/{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        "| Profile | Fixed | Matched PID | Run-2 BC | H8 | H9 | H10 | H11 BC | H11 structured PID | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        p = row["policies"]
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {p['run2_bc']['primary_iae']} | "
            f"{p['h8_dagger']['primary_iae']} | {p['h9_dagger']['primary_iae']} | "
            f"{p['h10_dagger']['primary_iae']} | {p['h11_family_bc']['primary_iae']} | "
            f"{p['h11_dagger']['primary_iae']} | {p['h11_dagger']['false_action_s4']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--evaluate", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = Freeze.verify_evaluation() if args.verify else run_evaluation()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())