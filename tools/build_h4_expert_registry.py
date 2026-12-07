"""Create a hashed, frozen H4 expert registry from the declared model files."""

from __future__ import annotations

import argparse

from h4_experts import build_expert_registry, save_expert_registry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="tuned/h4_expert_registry_b1_sanity_20261207.json")
    args = parser.parse_args(argv)
    registry = build_expert_registry()
    path = save_expert_registry(registry, args.output)
    print(f"registry: {path}")
    print(f"sha256: {registry['registry_sha256']}")
    print(f"ODE products: {len(registry['level_2']['products'])}")
    print("level-2 entries include product PID gains and exact-product-model MPC references")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())