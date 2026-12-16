"""Evaluate the frozen C1 H6 candidate once on fresh train-only noise."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_evaluation as Evaluation
import c1_g0 as G0
import c1_g1_protocol as G1
import c1_h6_eval_protocol as Eval
import c1_training as Training
import plant_c1 as Plant
from c1_policy import C1CNN
from tools import freeze_c1_h6_eval as Freeze

RESULT_PATH = Freeze.RESULT_PATH
REPORT_PATH = Freeze.REPORT_PATH
PROFILE_ROWS_DIR = ROOT / "diagnostics" / "c1_h6_eval_recovery" / "profiles"


def _read(path) -> dict[str, Any]:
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


def _profiles_and_gains(screen):
    indices = screen["selected_hard_profiles"]
    profile_rows, gains = [], []
    for index in indices:
        rng = np.random.default_rng(G1.profile_seed(index))
        params = Plant.sample_profile(rng)
        switch = Plant.sample_switch_profile(rng, params)
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning" / f"profile_{index:03d}.json")
        screen_row = screen["profiles"][index]
        if (G0.profile_fingerprint(params) != screen_row["profile_sha256"]
                or G0.profile_fingerprint(switch) != screen_row["switch_sha256"]
                or fit["profile_sha256"] != screen_row["profile_sha256"]
                or fit["switch_sha256"] != screen_row["switch_sha256"]):
            raise ValueError(f"H6 frozen profile/gain fingerprints mismatch at index {index}")
        profile_rows.append((params, switch))
        gains.append(fit)
    params = {key: np.concatenate([row[0][key] for row in profile_rows], axis=0)
              for key in profile_rows[0][0]}
    switches = {key: np.concatenate([row[1][key] for row in profile_rows], axis=0)
                for key in profile_rows[0][1]}
    initial = np.asarray([row["initial_gains"] for row in gains], dtype=float)
    target = np.asarray([row["switch_gains"] for row in gains], dtype=float)
    return indices, params, switches, initial, target


def _load_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = C1CNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _profile_result(local_index, profile_index, profiles, switches, initial, target,
                    fixed_gains, policies, noise, manifest_sha256):
    params = {key: value[local_index:local_index + 1].copy() for key, value in profiles.items()}
    switch = {key: value[local_index:local_index + 1].copy() for key, value in switches.items()}
    one_noise = noise[local_index:local_index + 1]
    one_initial = initial[local_index:local_index + 1]
    one_target = target[local_index:local_index + 1]
    row: dict[str, Any] = {
        "profile_index": int(profile_index),
        "noise_seeds": one_noise.reshape(-1).tolist(),
        "paired_policies": {},
    }
    for name, model in policies.items():
        result = Evaluation.evaluate_paired(
            params, switch, fixed_gains, one_initial, one_target, one_noise, policy=model)
        if name == "run2_bc":
            row["fixed"] = result["fixed"][0]
            row["profile_tuned"] = result["profile_tuned"][0]
        row["paired_policies"][name] = result["cnn"][0]
    row["manifest_sha256"] = manifest_sha256
    return row


def _technical_failure(error, *, active_profile=None):
    result = {
        "status": "NOT EVALUATED / TECHNICAL FAILURE",
        "error": repr(error),
        "traceback": traceback.format_exc(),
        "active_profile": active_profile,
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if not RESULT_PATH.exists():
        G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    _update_registry(evaluation_status=result["status"], technical_failure=result,
                     validation_opened=False, independent_test_opened=False)
    return result


def _evaluate_profiles(indices, profiles, switches, initial, target, fixed_gains, policies,
                       manifest_sha256):
    PROFILE_ROWS_DIR.mkdir(parents=True, exist_ok=True)
    noise = Eval.evaluation_noise()
    for local_index, profile_index in enumerate(indices):
        path = PROFILE_ROWS_DIR / f"profile_{local_index:02d}.json"
        seeds = noise[local_index].reshape(-1).tolist()
        if path.is_file():
            row = _read(path)
            if (row.get("noise_seeds") != seeds
                    or row.get("manifest_sha256") != manifest_sha256):
                raise ValueError(f"H6 profile row {local_index} disagrees with frozen seeds/manifest")
            registry = _read(Freeze.REGISTRY_PATH)
            if registry.get("evaluation_active_profile") == local_index:
                _update_registry(evaluation_active_profile=None,
                                 profiles_completed=max(registry.get("profiles_completed", 0), local_index + 1))
            continue
        registry = _read(Freeze.REGISTRY_PATH)
        if registry.get("evaluation_active_profile") is not None:
            _technical_failure("unfinished active profile evaluation; do not replay noise",
                               active_profile=registry["evaluation_active_profile"])
            raise RuntimeError("H6 evaluation interrupted inside a profile; stop without replay")
        _update_registry(evaluation_seed_status="consumed",
                         evaluation_active_profile=local_index,
                         stage="paired_train_only_evaluation")
        row = _profile_result(local_index, profile_index, profiles, switches, initial, target,
                              fixed_gains, policies, noise, manifest_sha256)
        G0.atomic_write_json(path, row, create_only=True)
        _update_registry(evaluation_active_profile=None, profiles_completed=local_index + 1)
    return [_read(PROFILE_ROWS_DIR / f"profile_{index:02d}.json")
            for index in range(len(indices))]


def _rows(rows, controller):
    return [{"primary_iae": row["paired_policies"][controller]["primary_iae"],
             "divergence": row["paired_policies"][controller]["divergence"],
             "false_action_s4": row["paired_policies"][controller]["false_action_s4"]}
            for row in rows]


def run_evaluation():
    freeze_result = Freeze.verify_eval()
    manifest, registry = _read(Freeze.MANIFEST_PATH), _read(Freeze.REGISTRY_PATH)
    if freeze_result.get("manifest_sha256") != _sha256(Freeze.MANIFEST_PATH):
        raise ValueError("H6 evaluation freeze binding mismatch")
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    if registry.get("evaluation_status") == "NOT_STARTED":
        _update_registry(evaluation_status="RUNNING", evaluation_run_count=1,
                         started_utc=datetime.now(timezone.utc).isoformat(),
                         validation_opened=False, independent_test_opened=False)
    elif registry.get("evaluation_status") != "RUNNING" or registry.get("evaluation_run_count") != 1:
        raise RuntimeError("H6 train-only evaluation has a one-use budget")
    try:
        screen = _read(Freeze.G1_SCREEN)
        indices, profiles, switches, initial, target = _profiles_and_gains(screen)
        fixed_gains = np.asarray(_read(Freeze.G0_RESULT)["robust_pid_gains"], dtype=float)
        policies = {
            "run2_bc": _load_policy(Freeze.RUN2_CHECKPOINT),
            "h5_dagger": _load_policy(Freeze.H5_CHECKPOINT),
            "h6_family_bc": _load_policy(Freeze.H6_BC_CHECKPOINT),
            "h6_dagger": _load_policy(Freeze.H6_CHECKPOINT),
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
    h6_rows, run2_rows = _rows(rows, "h6_dagger"), _rows(rows, "run2_bc")
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], h6_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, h6_rows)
    improvement = Eval.paired_iae_improvement(run2_rows, h6_rows)
    divergence = any(row["divergence"] for row in h6_rows)
    fa_values = [row["false_action_s4"] for row in h6_rows]
    max_fa = (max(float(value) for value in fa_values)
              if all(value is not None and np.isfinite(float(value)) for value in fa_values) else None)
    status = H6.h6_gate_status(overfit, family, divergence, max_fa, improvement)
    result = {
        "status": status,
        "evaluation_id": "C1-H6-run6-train-only-eval",
        "train_only": True,
        "validation_opened": False,
        "independent_test_opened": False,
        "gates": {"overfit": overfit, "family": family,
                  "paired_iae_improvement_vs_run2_BC": improvement,
                  "divergence": divergence, "max_s4_false_action": max_fa},
        "profiles": rows,
        "evaluation_seed_block": Eval.EVALUATION_SEEDS,
        "candidate_checkpoint_sha256": _sha256(Freeze.H6_CHECKPOINT),
        "training_manifest_sha256": manifest["training_manifest_sha256"],
        "evaluation_manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, _render_report(result), create_only=True)
    _update_registry(evaluation_status="COMPLETED", h6_gate_status=status,
                     evaluation_result_sha256=_sha256(RESULT_PATH),
                     completed_utc=datetime.now(timezone.utc).isoformat(),
                     validation_opened=False, independent_test_opened=False)
    return result


def _render_report(result):
    gates = result["gates"]
    lines = [
        "# C1 H6 train-only evaluation result",
        "",
        f"**Status:** `{result['status']}`. Validation and independent-test blocks were not opened.",
        f"Overfit closure `{gates['overfit'].get('closure_ratio_of_means')}`; family closure `{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 vs run-2 BC `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        "| Profile | Fixed IAE | Matched PID | Run-2 BC | H5 DAgger | H6 BC | H6 DAgger | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {row['paired_policies']['run2_bc']['primary_iae']} | "
            f"{row['paired_policies']['h5_dagger']['primary_iae']} | "
            f"{row['paired_policies']['h6_family_bc']['primary_iae']} | "
            f"{row['paired_policies']['h6_dagger']['primary_iae']} | "
            f"{row['paired_policies']['h6_dagger']['false_action_s4']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--evaluate", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = Freeze.verify_eval() if args.verify else run_evaluation()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())