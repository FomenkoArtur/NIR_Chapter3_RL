"""Create a SHA-256 manifest for files frozen before a future experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def _safe_project_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("manifest inputs must be project-relative paths without '..'")
    path = (root / relative).resolve()
    root_resolved = root.resolve()
    if path != root_resolved and root_resolved not in path.parents:
        raise ValueError("manifest input resolves outside the project root")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def build_manifest(root, relative_paths, generated_at=None):
    root = Path(root).resolve()
    unique = list(dict.fromkeys(str(Path(item).as_posix()) for item in relative_paths))
    if not unique:
        raise ValueError("at least one file is required")
    files = []
    for relative in unique:
        path = _safe_project_path(root, relative)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append({"path": relative, "sha256": digest, "size_bytes": path.stat().st_size})
    return {
        "schema": "pre-run-sha256-manifest-v1",
        "generated_at_utc": generated_at or datetime.now(timezone.utc).isoformat(),
        "files": files,
    }


def write_manifest(root, relative_paths, output, generated_at=None):
    root = Path(root).resolve()
    output = Path(output)
    if output.is_absolute():
        try:
            output_relative = output.resolve().relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError("manifest output must be inside the project root") from exc
    else:
        output_relative = output.as_posix()
    output_path = Path(output_relative)
    if output_path.is_absolute() or ".." in output_path.parts:
        raise ValueError("manifest output must be a project-relative path without '..'")
    if output_relative in {Path(item).as_posix() for item in relative_paths}:
        raise ValueError("manifest cannot include itself as an input")
    target = (root / output_relative).resolve()
    if root not in target.parents:
        raise ValueError("manifest output must be inside the project root")
    if target.exists():
        raise FileExistsError(target)
    payload = build_manifest(root, relative_paths, generated_at)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8", newline="\n")
    return target, payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("files", nargs="+", help="project-relative files to freeze")
    args = parser.parse_args(argv)
    target, payload = write_manifest(args.root, args.files, args.output)
    print(f"wrote {len(payload['files'])} SHA-256 entries to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
