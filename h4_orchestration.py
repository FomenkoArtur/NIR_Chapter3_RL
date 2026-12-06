"""Checkpointed three-phase H4 training orchestration (never auto-started)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import psutil
import torch

from h4_curriculum import CurriculumState, H4Curriculum
from h4_training import H4ThreePhaseTrainer


@dataclass(frozen=True)
class H4RunBudget:
    """B1 fixed per-level budget; smoke budgets must be passed explicitly."""

    bc_epochs: int = 50
    privileged_ppo_updates: int = 100
    dagger_rounds: int = 10
    policy_ppo_updates: int = 50
    batch_size: int = 64
    horizon: int = 140

    def __post_init__(self):
        values = asdict(self)
        if any(int(value) != value or value < 1 for value in values.values()):
            raise ValueError("all H4 run budget fields must be positive integers")
        if self.horizon < 2:
            raise ValueError("horizon must include at least two observations")

    @property
    def on_policy_transitions_per_level(self):
        return self.batch_size * (self.horizon - 1) * (
            self.privileged_ppo_updates + self.dagger_rounds + self.policy_ppo_updates)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"unsupported report metadata type: {type(value).__name__}")


def _atomic_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=destination.parent)
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(_json_safe(payload), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def _atomic_torch_save(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=destination.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _derive_seed(root_seed, run_index, level, phase_index, update, stream_id):
    sequence = np.random.SeedSequence(
        [int(root_seed), int(run_index), int(level), int(phase_index), int(update), int(stream_id)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _config_hash(model, budget, learning_rate, source_commit, run_seed,
                 expert_registry_hash, validation_profiles_hash, curriculum):
    material = {
        "model": {"window": model.window, "latent_dim": model.latent_dim,
                  "hidden": model.hidden, "du_max": model.du_max},
        "budget": asdict(budget), "learning_rate": float(learning_rate),
        "source_commit": str(source_commit), "run_seed": int(run_seed),
        "expert_registry_hash": expert_registry_hash,
        "validation_profiles_hash": validation_profiles_hash,
        "curriculum": {"expansion_step": curriculum.expansion_step,
                       "required_successes": curriculum.required_successes,
                       "finite_fraction": curriculum.finite_fraction,
                       "max_reference_iae_ratio": curriculum.max_reference_iae_ratio},
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class H4TrainingOrchestrator:
    """Run fixed BC/PPO, DAgger, and frozen-encoder PPO budgets with resume.

    Callers must provide a validation-only callback returning `finite_fraction`
    and `median_iae_ratio`; this class has no final/control data interface.
    """

    _PHASES = ("bc", "privileged_ppo", "dagger", "policy_ppo")

    def __init__(self, trainer: H4ThreePhaseTrainer, collector, validation_fn,
                 output_dir, run_seed, budget=None, source_commit="unknown",
                 curriculum=None, expert_registry_hash=None,
                 validation_profiles_hash=None, require_clean_source=True):
        if not isinstance(trainer, H4ThreePhaseTrainer):
            raise TypeError("trainer must be an H4ThreePhaseTrainer")
        if not callable(validation_fn):
            raise TypeError("validation_fn is required; training cannot select without validation")
        if not callable(getattr(collector, "collect", None)):
            raise TypeError("collector must provide collect(...)")
        if int(run_seed) != run_seed or run_seed < 0:
            raise ValueError("run_seed must be a nonnegative integer")
        self.trainer, self.collector, self.validation_fn = trainer, collector, validation_fn
        self.output_dir = Path(output_dir)
        self.run_seed = int(run_seed)
        torch.manual_seed(self.run_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.run_seed)
        self.budget = budget or H4RunBudget()
        self.source_commit = str(source_commit)
        self.expert_registry_hash = expert_registry_hash
        self.validation_profiles_hash = validation_profiles_hash
        self.require_clean_source = bool(require_clean_source)
        self.curriculum = curriculum or H4Curriculum()
        self.config_hash = _config_hash(
            trainer.model, self.budget, trainer.learning_rate, self.source_commit,
            self.run_seed, self.expert_registry_hash, self.validation_profiles_hash,
            self.curriculum)
        self.process = psutil.Process()
        self.total_transitions = 0
        self.dagger_buffer = None
        self.dagger_buffer_path = None
        self.dagger_buffer_sha256 = None
        self._cursor = {"level": self.curriculum.state.level, "phase": "bc", "next_update": 0}

    def _verify_frozen_source(self):
        if not self.require_clean_source:
            return
        if self.run_seed not in (68_000_001, 68_000_002, 68_000_003):
            raise RuntimeError("run seed is outside the three preregistered B1 attempts")
        if self.budget != H4RunBudget():
            raise RuntimeError("main H4 runs must use the exact preregistered per-level budget")
        for label, digest in (("expert registry", self.expert_registry_hash),
                              ("validation profile set", self.validation_profiles_hash)):
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise RuntimeError(f"training requires a frozen SHA-256 hash for the {label}")
        if not re.fullmatch(r"[0-9a-fA-F]{40,64}", self.source_commit):
            raise RuntimeError("training requires an explicit frozen source commit hash")
        root = Path(__file__).resolve().parent
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                              capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                                cwd=root, check=True, capture_output=True, text=True).stdout
        if head.lower() != self.source_commit.lower() or status.strip():
            raise RuntimeError("H4 training requires a clean worktree at the declared source commit")

    def _phase_budget(self, phase):
        return {"bc": self.budget.bc_epochs,
                "privileged_ppo": self.budget.privileged_ppo_updates,
                "dagger": self.budget.dagger_rounds,
                "policy_ppo": self.budget.policy_ppo_updates}[phase]

    def _collect(self, phase, level, update, behavior="policy"):
        phase_name = {"bc": "privileged", "privileged_ppo": "privileged",
                      "dagger": "adaptation", "policy_ppo": "policy"}[phase]
        adr = self.curriculum.state.adr_progress
        phase_index = self._PHASES.index(phase)
        run_index = self.run_seed - 68_000_001
        seed = self.run_seed + level * 1_000_000 + phase_index * 10_000 + update
        seed_streams = {
            "profile_seed": _derive_seed(61_000_000, run_index, level, phase_index, update, 0),
            "disturbance_seed": _derive_seed(61_000_000, run_index, level, phase_index, update, 1),
            "sensor_seed": _derive_seed(61_000_000, run_index, level, phase_index, update, 2),
        }
        return self.collector.collect(
            self.trainer.model, level=level, batch_size=self.budget.batch_size,
            seed=seed, adr_progress=adr, phase=phase_name,
            device=self.trainer.device, split="train", horizon=self.budget.horizon,
            behavior=behavior, seed_streams=seed_streams)

    def _validate_and_record(self, level, phase, update, train_metrics, rollout_telemetry):
        started = time.perf_counter()
        validation_seed = 62_000_000 + level * 100_000
        validation = self.validation_fn(self.trainer.model, level, self.curriculum.state.adr_progress,
                                        validation_seed)
        if not isinstance(validation, dict):
            raise TypeError("validation_fn must return a metric dictionary")
        if validation.get("split") not in (None, "validation"):
            raise ValueError("ADR and selection may only use the validation split")
        if "finite_fraction" not in validation or "median_iae_ratio" not in validation:
            raise ValueError("validation must include finite_fraction and median_iae_ratio")
        adr_report = self.curriculum.observe_validation(
            validation["finite_fraction"], validation["median_iae_ratio"])
        memory = self.process.memory_info().rss
        record = {
            "schema": "h4-validation-update-v1", "run_seed": self.run_seed,
            "level": level, "phase": phase, "update": update,
            "source_commit": self.source_commit, "config_hash": self.config_hash,
            "training": train_metrics, "rollout": rollout_telemetry,
            "validation": validation, "adr": adr_report,
            "runtime": {"validation_seconds": time.perf_counter() - started,
                        "rss_bytes": int(memory), "device": str(self.trainer.device),
                        "cuda_available": bool(torch.cuda.is_available()),
                        "cuda_peak_bytes": (int(torch.cuda.max_memory_allocated(self.trainer.device))
                                            if self.trainer.device.type == "cuda" else 0)},
        }
        summary_path = self.output_dir / f"validation_L{level}_{phase}_{update:04d}.json"
        _atomic_json(summary_path, record)
        self._cursor = {"level": level, "phase": phase,
                        "next_update": update + 1, "adr": asdict(self.curriculum.state),
                        "total_transitions": self.total_transitions}
        checkpoint_path = self.output_dir / f"level_{level}" / "latest.pt"
        metadata = {"run_seed": self.run_seed, "level": level, "phase": phase,
                    "next_update": update + 1, "config_hash": self.config_hash,
                    "source_commit": self.source_commit,
                    "curriculum": asdict(self.curriculum.state),
                    "total_transitions": self.total_transitions,
                    "dagger_buffer_path": self.dagger_buffer_path,
                    "dagger_buffer_sha256": self.dagger_buffer_sha256,
                    "last_validation": str(summary_path)}
        self.trainer.save_checkpoint(checkpoint_path, metadata)
        return record

    def resume(self, checkpoint):
        metadata = self.trainer.load_checkpoint(checkpoint, expected_config=self.config_hash)
        if metadata.get("run_seed") != self.run_seed:
            raise ValueError("checkpoint run seed differs from the requested run")
        saved_level = int(metadata["level"])
        if "curriculum" in metadata:
            self.curriculum.state = CurriculumState(**metadata["curriculum"])
        self.total_transitions = int(metadata.get("total_transitions", 0))
        buffer_path = metadata.get("dagger_buffer_path")
        expected_buffer_hash = metadata.get("dagger_buffer_sha256")
        if buffer_path:
            if not Path(buffer_path).is_file() or _sha256_file(buffer_path) != expected_buffer_hash:
                raise ValueError("checkpoint DAgger replay buffer is missing or has a different hash")
            self.dagger_buffer = torch.load(buffer_path, map_location="cpu", weights_only=True)
            self.dagger_buffer_path = str(buffer_path)
            self.dagger_buffer_sha256 = expected_buffer_hash
        self._cursor = {"level": saved_level, "phase": metadata["phase"],
                        "next_update": int(metadata["next_update"]),
                        "adr": asdict(self.curriculum.state),
                        "total_transitions": self.total_transitions}
        return dict(self._cursor)

    def _append_dagger_batch(self, level, update, batch):
        if self.dagger_buffer is None:
            self.dagger_buffer = {key: value.detach().cpu().clone() for key, value in batch.items()}
        else:
            self.dagger_buffer = {key: torch.cat((self.dagger_buffer[key], value.detach().cpu()), dim=0)
                                  for key, value in batch.items()}
        path = self.output_dir / f"level_{level}" / f"dagger_buffer_round_{update + 1:02d}.pt"
        _atomic_torch_save(path, self.dagger_buffer)
        self.dagger_buffer_path = str(path.resolve())
        self.dagger_buffer_sha256 = _sha256_file(path)
        return self.dagger_buffer

    def advance_level(self):
        """Advance the fixed curriculum only after the current ADR envelope is complete."""
        current = self.curriculum.state.level
        if self.curriculum.state.adr_progress < 1.0:
            raise RuntimeError("cannot advance before validation expands ADR to the full envelope")
        new_level = self.curriculum.advance_level()
        self._cursor = {"level": new_level, "phase": "bc", "next_update": 0,
                        "adr": asdict(self.curriculum.state),
                        "total_transitions": self.total_transitions}
        _atomic_json(self.output_dir / f"level_{current}_curriculum_transition.json",
                     {"curriculum_transition": {"from": current, "to": new_level},
                      "adr": asdict(self.curriculum.state),
                      "source_commit": self.source_commit, "config_hash": self.config_hash})
        return new_level

    def _update(self, level, phase, update, demonstrations=None):
        started = time.perf_counter()
        if phase == "bc":
            if demonstrations is None:
                demonstrations, _ = self._collect("bc", level, 0, behavior="expert")
            metrics = self.trainer.privileged_imitation_update(demonstrations)
            telemetry = {"behavior": "expert-demo-reuse", "transitions": 0}
        else:
            batch, telemetry = self._collect(phase, level, update)
            self.total_transitions += telemetry["decisions"]
            telemetry["transitions"] = telemetry["decisions"]
            if phase == "privileged_ppo":
                metrics = self.trainer.privileged_ppo_update(batch)
            elif phase == "dagger":
                aggregate = self._append_dagger_batch(level, update, batch)
                metrics = self.trainer.adaptation_update(aggregate)
                telemetry["dagger_aggregate_transitions"] = int(aggregate["history"].shape[0])
            else:
                metrics = self.trainer.policy_update(batch)
        metrics = dict(metrics)
        metrics["update_seconds"] = time.perf_counter() - started
        metrics["rss_bytes_after_update"] = int(self.process.memory_info().rss)
        record = self._validate_and_record(level, phase, update, metrics, telemetry)
        return record, demonstrations

    def run_level(self, level, resume=False):
        self._verify_frozen_source()
        if int(level) != level or level not in (0, 1, 2):
            raise ValueError("level must be 0, 1, or 2")
        if self.curriculum.state.level != level:
            raise ValueError("curriculum level must match the requested training level")
        start_phase = self._cursor["phase"] if resume and self._cursor["level"] == level else "bc"
        start_update = self._cursor["next_update"] if resume and self._cursor["level"] == level else 0
        phase_start = self._PHASES.index(start_phase)
        demonstrations = None
        records = []
        for phase in self._PHASES[phase_start:]:
            first = start_update if phase == start_phase else 0
            if phase == "bc" and demonstrations is None:
                demonstrations, _ = self._collect("bc", level, 0, behavior="expert")
            for update in range(first, self._phase_budget(phase)):
                record, demonstrations = self._update(level, phase, update, demonstrations)
                records.append(record)
            start_update = 0
        completed_adr = self.curriculum.state.adr_progress >= 1.0
        status = "level_budget_complete" if completed_adr else "stopped_before_full_adr_envelope"
        result = {"status": status, "level": level,
                  "adr_progress": self.curriculum.state.adr_progress,
                  "records": len(records), "total_transitions": self.total_transitions,
                  "expected_on_policy_transition_budget": self.budget.on_policy_transitions_per_level,
                  "source_commit": self.source_commit, "config_hash": self.config_hash}
        _atomic_json(self.output_dir / f"level_{level}_summary.json", result)
        return result

    def run_curriculum(self, resume=False):
        """Run levels 0→1→2 in order and stop at the first incomplete ADR gate."""
        reports = []
        current = self.curriculum.state.level
        while current <= 2:
            report = self.run_level(current, resume=resume)
            reports.append(report)
            if report["status"] != "level_budget_complete" or current == 2:
                break
            current = self.advance_level()
            resume = False
        return {"levels": reports,
                "status": ("curriculum_complete" if reports and reports[-1]["level"] == 2
                           and reports[-1]["status"] == "level_budget_complete"
                           else "stopped_before_next_level"),
                "run_seed": self.run_seed, "source_commit": self.source_commit,
                "config_hash": self.config_hash, "total_transitions": self.total_transitions}
