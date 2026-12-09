"""Atomic state tracking for the one-use B5-C qualification seed block."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


SCHEMA = "b5-c-seed-registry-v1"
SEED_STATES = {"reserved", "consumed"}


def _validate_ranges(ledger):
    names = tuple(ledger)
    for name in names:
        bounds = ledger[name]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"invalid seed range for {name}")
        start, end = bounds
        if int(start) != start or int(end) != end or start < 0 or end < start:
            raise ValueError(f"invalid seed range for {name}")
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            a0, a1 = ledger[left]
            b0, b1 = ledger[right]
            if max(a0, b0) <= min(a1, b1):
                raise ValueError(f"seed blocks overlap: {left} and {right}")


def validate_fresh_seed_ledger(ledger, previous_ledgers):
    """Reject overlap inside the new allocation and with every listed prior block."""
    _validate_ranges(ledger)
    for previous_name, previous in previous_ledgers.items():
        for current_name, current_range in ledger.items():
            for old_name, old_range in previous.items():
                if max(current_range[0], old_range[0]) <= min(current_range[1], old_range[1]):
                    raise ValueError(
                        f"seed block reused: {current_name} overlaps {previous_name}.{old_name}")
    return True


@contextmanager
def _registry_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".write-lock")
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"seed registry is locked: {lock_path}") from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(f"pid={os.getpid()} time={time.time_ns()}\n")
            stream.flush()
            os.fsync(stream.fileno())
        yield path
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _atomic_replace(path, payload):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def read_registry(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    _validate_registry(payload)
    return payload


def _validate_registry(payload):
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected B5-C seed registry schema")
    if payload.get("seed_block_status") not in SEED_STATES:
        raise ValueError("seed registry status must be reserved or consumed")
    if payload.get("attempt_status") not in {
            "NOT_STARTED", "STARTED", "COMPLETED", "TECHNICAL_FAILURE"}:
        raise ValueError("invalid attempt status in seed registry")
    _validate_ranges(payload["seed_ledger"])


def initialize_registry(path, *, attempt_id, protocol_sha256, seed_ledger,
                        previous_ledgers):
    validate_fresh_seed_ledger(seed_ledger, previous_ledgers)
    path = Path(path)
    with _registry_lock(path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite seed registry: {path}")
        payload = {
            "schema": SCHEMA,
            "attempt_id": str(attempt_id),
            "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "protocol_sha256": str(protocol_sha256),
            "seed_block_status": "reserved",
            "seed_ledger": {key: list(value) for key, value in seed_ledger.items()},
            "previous_seed_ledgers": previous_ledgers,
            "attempt_status": "NOT_STARTED",
            "attempt_count": 0,
            "dry_runs": [],
            "consumed_at_local": None,
            "first_held_out_metric": None,
            "failure": None,
        }
        _atomic_replace(path, payload)
    return payload


def _mutate(path, update):
    path = Path(path)
    with _registry_lock(path):
        payload = read_registry(path)
        update(payload)
        _validate_registry(payload)
        _atomic_replace(path, payload)
    return payload


def record_dry_run(path, record):
    if record.get("status") not in {"PASS", "TECHNICAL_FAILURE"}:
        raise ValueError("dry-run status must be PASS or TECHNICAL_FAILURE")
    if record.get("seed_source") != "design_only":
        raise ValueError("dry-run must use design-only seeds")

    def update(payload):
        if payload["seed_block_status"] != "reserved":
            raise RuntimeError("cannot run a dry-run after qualification seeds are consumed")
        if payload["attempt_status"] != "NOT_STARTED":
            raise RuntimeError("cannot run a dry-run after qualification attempt starts")
        payload["dry_runs"].append(dict(record))

    return _mutate(path, update)


def start_attempt(path):
    def update(payload):
        if payload["seed_block_status"] != "reserved":
            raise RuntimeError("qualification seed block is not reserved")
        if payload["attempt_status"] != "NOT_STARTED" or payload["attempt_count"] != 0:
            raise RuntimeError("the single B5-C attempt has already started")
        if not any(item["status"] == "PASS" for item in payload["dry_runs"]):
            raise RuntimeError("a successful design-only dry-run is required")
        payload["attempt_status"] = "STARTED"
        payload["attempt_count"] = 1
        payload["attempt_started_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    return _mutate(path, update)


def consume_after_metric(path, metric):
    """Mark consumed only after a held-out evaluation metric has been computed."""
    required = {"controller", "mean_IAE", "profile_count", "evaluation_seed_range"}
    if not required.issubset(metric):
        raise ValueError("first held-out metric record is incomplete")
    if not math.isfinite(float(metric["mean_IAE"])) or float(metric["mean_IAE"]) < 0.0:
        raise ValueError("held-out mean IAE must be finite and nonnegative")

    def update(payload):
        if payload["seed_block_status"] != "reserved":
            raise RuntimeError("qualification seed block has already been consumed")
        if payload["attempt_status"] != "STARTED":
            raise RuntimeError("qualification attempt is not active")
        payload["seed_block_status"] = "consumed"
        payload["consumed_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        payload["first_held_out_metric"] = dict(metric)

    return _mutate(path, update)


def complete_attempt(path, scientific_status):
    if scientific_status not in {"PASS", "FAIL", "UNDEFINED"}:
        raise ValueError("completed qualification needs PASS, FAIL, or UNDEFINED")

    def update(payload):
        if payload["seed_block_status"] != "consumed":
            raise RuntimeError("cannot complete qualification before a held-out metric")
        if payload["attempt_status"] != "STARTED":
            raise RuntimeError("qualification attempt is not active")
        payload["attempt_status"] = "COMPLETED"
        payload["scientific_status"] = scientific_status
        payload["completed_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    return _mutate(path, update)


def record_technical_failure(path, details):
    def update(payload):
        if payload["attempt_status"] != "STARTED":
            raise RuntimeError("qualification attempt is not active")
        payload["attempt_status"] = "TECHNICAL_FAILURE"
        payload["failure"] = dict(details)
        payload["failed_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    return _mutate(path, update)
