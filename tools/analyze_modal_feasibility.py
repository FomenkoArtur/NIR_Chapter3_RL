"""PBH stabilizability/detectability analysis for frozen physical-plant models.

This is a Stage 2 structural feasibility check, not an LQR synthesis or a
closed-loop stability proof. Uncontrollable and unobservable modes are always
reported, including unstable modes that must not be discarded by reduction.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import plant_equations as O
from config import T_TOTAL
from gui.nomenclature import PRODUCT_OF

DEFAULT_TICKS = (40, 70, 85, 100)
DEFAULT_TARGET_RADIUS = 0.999
DEFAULT_RANK_TOLERANCE = 1e-8
DEFAULT_STABILITY_TOLERANCE = 1e-9


def _relative_rank(matrix, tolerance):
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if singular_values.size == 0 or singular_values[0] == 0.0:
        return 0
    return int(np.count_nonzero(singular_values > tolerance * singular_values[0]))


def analyze_modes(A, B, C, state_scale=None, rank_tolerance=DEFAULT_RANK_TOLERANCE,
                  stability_tolerance=DEFAULT_STABILITY_TOLERANCE,
                  target_radius=DEFAULT_TARGET_RADIUS):
    """Classify discrete modes using scaled PBH tests for (A,B) and (C,A)."""
    A, B, C = (np.asarray(value, dtype=float) for value in (A, B, C))
    if (A.ndim != 2 or A.shape[0] != A.shape[1] or B.ndim != 2 or B.shape[0] != A.shape[0]
            or C.ndim != 2 or C.shape[1] != A.shape[0]
            or not all(np.isfinite(value).all() for value in (A, B, C))):
        raise ValueError("A, B, C must be finite compatible matrices")
    n = A.shape[0]
    if state_scale is None:
        state_scale = np.ones(n, dtype=float)
    state_scale = np.asarray(state_scale, dtype=float).reshape(-1)
    if (state_scale.shape != (n,) or not np.isfinite(state_scale).all()
            or np.any(state_scale <= 0.0) or not 0.0 < rank_tolerance < 1.0
            or stability_tolerance <= 0.0 or not 0.0 < target_radius < 1.0):
        raise ValueError("invalid state scale or modal-analysis tolerances")

    # Similarity scaling improves the PBH rank tests without changing poles.
    A_scaled = (A * state_scale[None, :]) / state_scale[:, None]
    # Commands already use the common normalized actuator scale [-1, 1]. Keep B's
    # column magnitudes: unit-normalizing them would hide arbitrarily weak authority.
    B_scaled = B / state_scale[:, None]
    C_scaled = C * state_scale[None, :]
    poles = np.linalg.eigvals(A_scaled)
    identity = np.eye(n, dtype=complex)
    modes = []
    for pole in poles:
        pbh_control = np.hstack((pole * identity - A_scaled, B_scaled.astype(complex)))
        pbh_observe = np.vstack((pole * identity - A_scaled, C_scaled.astype(complex)))
        control_sv = np.linalg.svd(pbh_control, compute_uv=False)
        observe_sv = np.linalg.svd(pbh_observe, compute_uv=False)
        control_relative_min = float(control_sv[-1] / control_sv[0]) if control_sv[0] > 0.0 else 0.0
        observe_relative_min = float(observe_sv[-1] / observe_sv[0]) if observe_sv[0] > 0.0 else 0.0
        controllable = _relative_rank(pbh_control, rank_tolerance) == n
        observable = _relative_rank(pbh_observe, rank_tolerance) == n
        radius = float(abs(pole))
        category = ('controllable_observable' if controllable and observable else
                    'controllable_unobservable' if controllable else
                    'uncontrollable_observable' if observable else
                    'uncontrollable_unobservable')
        modes.append({
            "eigenvalue": [float(pole.real), float(pole.imag)],
            "radius": radius,
            "controllable": bool(controllable),
            "observable": bool(observable),
            "pbh_control_min_relative_singular_value": control_relative_min,
            "pbh_observe_min_relative_singular_value": observe_relative_min,
            "category": category,
            "mathematically_stable": bool(radius < 1.0 - stability_tolerance),
            "inside_requested_radius": bool(radius < target_radius),
        })

    uncontrollable = [mode for mode in modes if not mode["controllable"]]
    unobservable = [mode for mode in modes if not mode["observable"]]
    uncontrollable_visible = [mode for mode in modes
                              if not mode["controllable"] and mode["observable"]]
    near_unit = [mode for mode in modes if mode["radius"] >= target_radius]
    max_radius = lambda group: max((mode["radius"] for mode in group), default=0.0)
    stabilizable = all(mode["mathematically_stable"] for mode in uncontrollable)
    detectable = all(mode["mathematically_stable"] for mode in unobservable)
    output_target_possible = all(mode["radius"] < target_radius for mode in uncontrollable_visible)
    target_structural = bool(stabilizable and detectable and output_target_possible)
    return {
        "state_dimension": int(n),
        "input_dimension": int(B.shape[1]),
        "output_dimension": int(C.shape[0]),
        "rank_tolerance_relative": float(rank_tolerance),
        "actuator_scaling": "native normalized command units; B columns are not independently normalized",
        "stability_tolerance": float(stability_tolerance),
        "requested_output_radius": float(target_radius),
        "stabilizable": bool(stabilizable),
        "detectable": bool(detectable),
        "output_margin_structurally_possible": bool(output_target_possible),
        "stage3_structural_precondition": target_structural,
        "uncontrollable_mode_count": len(uncontrollable),
        "unobservable_mode_count": len(unobservable),
        "uncontrollable_spectral_radius": max_radius(uncontrollable),
        "unobservable_spectral_radius": max_radius(unobservable),
        "uncontrollable_output_visible_radius": max_radius(uncontrollable_visible),
        "near_unit_mode_threshold": float(target_radius),
        "near_unit_mode_count": len(near_unit),
        "near_unit_modes": near_unit,
        "modes": modes,
        "blocking_uncontrollable_visible_modes": [mode for mode in uncontrollable_visible
                                                   if mode["radius"] >= target_radius],
        "discarded_nonstable_modes": [mode for mode in modes
                                      if (not mode["controllable"] or not mode["observable"])
                                      and not mode["mathematically_stable"]],
        "interpretation": (
            "PBH establishes structural necessity only; it does not prove that a constrained output-feedback LQR "
            "meets the target. Uncontrollable visible modes must lie inside the requested output radius, and all "
            "unobservable/uncontrollable discarded modes must be asymptotically stable."
        ),
    }


def analyze_operating_point(product, tick, target_radius=DEFAULT_TARGET_RADIUS,
                            rank_tolerance=DEFAULT_RANK_TOLERANCE):
    if product not in O.PRODUCTS:
        raise ValueError(f"unknown product {product!r}")
    tick = int(tick)
    if not 0 <= tick < T_TOTAL:
        raise ValueError(f"tick must be in [0, {T_TOTAL - 1}]")
    params = O.product_params(product, 1)
    x_star, states = O.nominal_program(params, T_TOTAL, states=True)
    bands = O.band(x_star)
    A, B, C = O.linearize(params, tick, states[0, tick], bands[0, tick])
    state_scale = np.maximum(np.max(np.abs(states[0]), axis=0), 1.0)
    result = analyze_modes(A, B, C, state_scale, rank_tolerance,
                           target_radius=target_radius)
    product_key = next((key for key, name in PRODUCT_OF.items() if name == product), product)
    result.update({"product_key": product_key, "product": product, "tick": tick,
                   "nominal_output": x_star[0, tick].tolist(),
                   "state_scale": state_scale.tolist()})
    return result


def build_report(products=None, ticks=DEFAULT_TICKS, target_radius=DEFAULT_TARGET_RADIUS,
                 rank_tolerance=DEFAULT_RANK_TOLERANCE):
    products = list(O.PRODUCTS) if products is None else list(products)
    ticks = tuple(int(tick) for tick in ticks)
    if not products or any(product not in O.PRODUCTS for product in products):
        raise ValueError("products must be selected from plant_equations.PRODUCTS")
    if not ticks or any(tick < 0 or tick >= T_TOTAL for tick in ticks):
        raise ValueError("all operating ticks must be valid simulation ticks")
    cases = [analyze_operating_point(product, tick, target_radius, rank_tolerance)
             for product in products for tick in ticks]
    return {
        "study": "frozen-time PBH stabilizability and detectability feasibility (Stage 2)",
        "model": "plant_equations.linearize; discrete (A,B,C), normalized outputs and native normalized actuator units",
        "products": products,
        "ticks": list(ticks),
        "target_output_spectral_radius": float(target_radius),
        "rank_tolerance_relative": float(rank_tolerance),
        "cases": cases,
        "summary": {
            "case_count": len(cases),
            "stabilizable_cases": sum(case["stabilizable"] for case in cases),
            "detectable_cases": sum(case["detectable"] for case in cases),
            "structurally_feasible_target_cases": sum(case["stage3_structural_precondition"] for case in cases),
            "all_cases_stabilizable": all(case["stabilizable"] for case in cases),
            "all_cases_detectable": all(case["detectable"] for case in cases),
            "all_cases_structurally_feasible": all(case["stage3_structural_precondition"] for case in cases),
        },
        "stage3_stage4_started": False,
        "scope_limit": (
            "Frozen-time structural screen only. No LQR/LQI/observer was synthesized, no nonlinear controller "
            "acceptance or training was run, and structural feasibility is necessary but not sufficient."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", default=",".join(PRODUCT_OF),
                        help="GUI product keys separated by commas (default: all)")
    parser.add_argument("--ticks", default=",".join(map(str, DEFAULT_TICKS)), help="frozen-time ticks")
    parser.add_argument("--target-radius", type=float, default=DEFAULT_TARGET_RADIUS)
    parser.add_argument("--rank-tolerance", type=float, default=DEFAULT_RANK_TOLERANCE)
    parser.add_argument("--output", default=os.path.join(ROOT, "diagnostics", "modal_feasibility.json"))
    args = parser.parse_args(argv)
    try:
        product_keys = [value.strip() for value in args.products.split(",") if value.strip()]
        products = [PRODUCT_OF.get(key, key) for key in product_keys]
        report = build_report(products,
                              [int(value) for value in args.ticks.split(",") if value.strip()],
                              args.target_radius, args.rank_tolerance)
    except (ValueError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print("product | tick | stab | detect | rho_unctrl-visible | target_structural | min_PBH_control | min_PBH_observe")
    for case in report["cases"]:
        control_margin = min(mode["pbh_control_min_relative_singular_value"] for mode in case["modes"])
        observe_margin = min(mode["pbh_observe_min_relative_singular_value"] for mode in case["modes"])
        print(f"{case['product_key']} | {case['tick']} | {case['stabilizable']} | {case['detectable']} | "
              f"{case['uncontrollable_output_visible_radius']:.8f} | "
              f"{case['stage3_structural_precondition']} | {control_margin:.3e} | {observe_margin:.3e}")
    print(f"JSON report: {os.path.abspath(args.output)}")
    print("A full-state incremental-LQI feasibility sweep was evaluated; output-feedback LQI was not evaluated or accepted.")
    print("Stage 4/CNN training: NOT STARTED; remains blocked by the Stage 3 feasibility FAIL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
