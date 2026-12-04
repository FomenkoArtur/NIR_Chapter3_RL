"""Inventory checkpoint hashes without deserializing potentially unsafe files.

Weights in this project predate the provenance protocol. Their training
configuration and seeds are intentionally recorded as unknown unless a
separate, verifiable run manifest is supplied.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


CONFIG_FILES = ('config_rl.py', 'config_rl_ode.py', 'rl_core_ode.py')
SKIP_DIRS = {'.git', '.venv-test', 'venv', '__pycache__'}
DEFAULT_OUTPUT = Path('diagnostics/checkpoint_provenance.json')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_files(root):
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(directory for directory in dirs if directory not in SKIP_DIRS)
        for name in sorted(files):
            if name.lower().endswith('.pt'):
                yield Path(current) / name


def build_manifest(root):
    root = Path(root).resolve()
    checkpoints = []
    for path in sorted(_checkpoint_files(root)):
        relative = path.relative_to(root).as_posix()
        checkpoints.append({
            'path': relative,
            'size_bytes': path.stat().st_size,
            'sha256': sha256_file(path),
            'training_configuration': None,
            'random_seeds': None,
            'training_run_id': None,
            'provenance_status': 'UNVERIFIED_LEGACY_ARTIFACT',
            'allowed_use': 'diagnostic comparison only; not accepted as residual-network initialization',
        })

    context = {}
    for filename in CONFIG_FILES:
        path = root / filename
        if path.is_file():
            context[filename] = {'sha256': sha256_file(path), 'role': 'current repository snapshot only; not evidence of training configuration'}

    return {
        'schema_version': 1,
        'inventory_scope': 'all project .pt files outside VCS/virtual-environment/cache directories',
        'deserialization_performed': False,
        'checkpoint_count': len(checkpoints),
        'current_code_context_hashes': context,
        'checkpoints': checkpoints,
        'policy': 'Existing checkpoint contents are not loaded by this inventory. Unknown training configurations and seeds remain null; files with unverified provenance must not initialize a CNN residual.',
    }


def write_manifest(root, output):
    root, output = Path(root).resolve(), Path(output)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(root)
    with open(output, 'w', encoding='utf-8', newline='') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return output, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    output, manifest = write_manifest(args.root, args.output)
    print(f"Inventoried {manifest['checkpoint_count']} checkpoints without deserialization.")
    print(f'Manifest: {output}')
    print('Training configurations/seeds remain unknown unless independently verified.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
