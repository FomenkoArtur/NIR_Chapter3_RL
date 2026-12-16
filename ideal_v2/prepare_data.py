"""Однократная генерация новых split с защитой запечатанного теста."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from step2_family import sample_family


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SPLITS = (
    ("v2_train", 2_000, 412001),
    ("v2_val", 500, 412002),
    ("v2_valb", 500, 412003),
    ("v2_test", 500, 412004),
)


def verify_existing_splits() -> dict:
    """Проверяет train/val/valb по seed, не читая байты sealed v2_test."""
    manifest_path = RESULTS_DIR / "v2_data_generation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, size, seed in SPLITS[:3]:
        path = DATA_DIR / f"{name}.npz"
        with np.load(path, allow_pickle=False) as archive:
            actual = {key: archive[key].copy() for key in archive.files}
        expected = sample_family(np.random.default_rng(seed), size)
        if actual.keys() != expected.keys():
            raise ValueError(f"different keys in {name}")
        for key in expected:
            equal_nan = np.issubdtype(expected[key].dtype, np.floating)
            if not np.array_equal(actual[key], expected[key], equal_nan=equal_nan):
                raise ValueError(f"{name} does not match registered seed {seed}: {key}")
        if manifest["splits"][name]["objects"] != size:
            raise ValueError(f"wrong object count in manifest for {name}")

    test_meta = manifest["splits"]["v2_test"]
    test_seal = (DATA_DIR / "v2_test.sha256").read_text(encoding="ascii").split()
    test_size = (DATA_DIR / "v2_test.npz").stat().st_size
    if test_meta["objects"] != 500 or test_meta["seed"] != 412004:
        raise ValueError("unexpected v2_test metadata")
    if len(test_seal) < 2 or test_seal[0] != manifest["v2_test_sha256"]:
        raise ValueError("v2_test seal and manifest disagree")
    if test_seal[1] != "v2_test.npz" or test_size < 1_000:
        raise ValueError("v2_test file or seal is missing/invalid")
    if manifest.get("v2_test_loaded_or_evaluated") is not False:
        raise ValueError("manifest reports that v2_test was accessed")
    return {
        "verified_splits": ["v2_train", "v2_val", "v2_valb"],
        "train_splits_match_sample_family_seeds": True,
        "v2_test_manifest_and_seal_match": True,
        "v2_test_file_size_bytes": test_size,
        "v2_test_payload_opened": False,
    }


def _serialize_split(split: dict[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **split)
    return buffer.getvalue()


def generate_splits() -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = [DATA_DIR / f"{name}.npz" for name, _, _ in SPLITS]
    seal_path = DATA_DIR / "v2_test.sha256"
    existing = [path for path in paths if path.exists()]
    if existing or seal_path.exists():
        raise FileExistsError(
            "v2-данные уже существуют; повторная генерация запрещена: "
            + ", ".join(path.name for path in existing))

    summaries = {}
    test_digest = None
    for name, size, seed in SPLITS:
        objects = sample_family(np.random.default_rng(seed), size)
        payload = _serialize_split(objects)
        path = DATA_DIR / f"{name}.npz"
        path.write_bytes(payload)
        summaries[name] = {
            "objects": size,
            "seed": seed,
            "kind_counts": {
                kind: int(np.sum(objects["kind"] == kind))
                for kind in ("unstable", "oscillatory", "sign")
            },
        }
        if name == "v2_test":
            test_digest = hashlib.sha256(payload).hexdigest()
            seal_path.write_text(test_digest + "  v2_test.npz\n", encoding="ascii")

    result = {
        "splits": summaries,
        "v2_test_sha256": test_digest,
        "v2_test_loaded_or_evaluated": False,
        "historical_seeds": [260613, 261373, 20521827, 31521227],
    }
    output = RESULTS_DIR / "v2_data_generation.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    generate_splits()