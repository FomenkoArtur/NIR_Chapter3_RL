import hashlib

import pytest

from tools.create_hash_manifest import build_manifest, write_manifest


def test_manifest_hashes_files_and_deduplicates_paths(tmp_path):
    source = tmp_path / "protocol.md"
    source.write_bytes(b"frozen\n")

    manifest = build_manifest(tmp_path, ["protocol.md", "protocol.md"], generated_at="fixed")

    assert manifest["generated_at_utc"] == "fixed"
    assert manifest["files"] == [{
        "path": "protocol.md",
        "sha256": hashlib.sha256(b"frozen\n").hexdigest(),
        "size_bytes": 7,
    }]


def test_manifest_rejects_parent_escape_and_missing_files(tmp_path):
    with pytest.raises(ValueError, match="project-relative"):
        build_manifest(tmp_path, ["../outside"])
    with pytest.raises(FileNotFoundError):
        build_manifest(tmp_path, ["missing.md"])


def test_manifest_write_is_create_only_and_does_not_hash_itself(tmp_path):
    source = tmp_path / "protocol.md"
    source.write_text("frozen", encoding="utf-8")

    target, manifest = write_manifest(tmp_path, ["protocol.md"], "manifest.json", generated_at="fixed")

    assert target.exists()
    assert [item["path"] for item in manifest["files"]] == ["protocol.md"]
    with pytest.raises(FileExistsError):
        write_manifest(tmp_path, ["protocol.md"], "manifest.json", generated_at="fixed")


def test_manifest_rejects_output_outside_project(tmp_path):
    source = tmp_path / "protocol.md"
    source.write_text("frozen", encoding="utf-8")
    with pytest.raises(ValueError, match="inside the project root"):
        write_manifest(tmp_path, ["protocol.md"], tmp_path.parent / "outside.json")
