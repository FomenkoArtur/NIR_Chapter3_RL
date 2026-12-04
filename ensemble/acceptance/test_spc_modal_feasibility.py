import numpy as np
import pytest

from tools.spc_shadow import calibrate_limit, episode_alarm_recovery, ewma_statistic, select_lambda
from tools.validate_k import wilson_interval


def test_ewma_uses_tick_specific_baseline_and_variance_standardization():
    mean = np.array([0.4, 0.45, 0.5, 0.55])
    sigma = np.array([0.1, 0.2, 0.3, 0.4])
    statistic = ewma_statistic(mean[None, :], mean, sigma, 0.2)

    assert statistic.shape == (1, 4)
    assert np.allclose(statistic, 0.0)
    with pytest.raises(ValueError):
        ewma_statistic(np.zeros((1, 4)), mean, np.zeros(3), 0.2)


def test_lambda_selection_uses_design_only_and_detects_a_persistent_shift():
    baseline = np.zeros(20)
    sigma = np.ones(20)
    design = np.zeros((3, 4, 20))
    design[:, :, 8:] = 5.0
    selected, scores = select_lambda(design, baseline, sigma, [8, 8, 8], candidates=(0.1, 0.3))

    assert selected in (0.1, 0.3)
    assert len(scores) == 2
    assert min(row["mean_detection_delay"] for row in scores) <= 1.0


def test_calibrated_limit_meets_wilson_ucb_without_changing_official_gate():
    maxima = np.linspace(0.5, 4.0, 1000)
    limit, report = calibrate_limit(maxima, wilson_upper=lambda events, n: wilson_interval(events, n)[1])

    assert limit > 0.0
    assert report["wilson_ucb95"] <= 0.05
    assert report["events"] <= report["episodes"]


def test_calibrated_limit_can_keep_a_three_percent_wilson_margin():
    maxima = np.linspace(0.5, 4.0, 1000)
    _, report = calibrate_limit(maxima, max_episode_rate=0.03,
                                wilson_upper=lambda events, n: wilson_interval(events, n)[1])

    assert report["wilson_ucb95"] <= 0.03


def test_ewma_recovery_requires_signal_then_dwell_and_staying_inside():
    statistic = np.array([[0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
                          [0.0, 4.0, 0.0, 0.0, 0.0, 4.0]])
    report = episode_alarm_recovery(statistic, limit=3.0, onset=1, dwell=3)

    assert report["signal_episodes"] == 2
    assert report["recovered_and_stayed_in_control"] == 1
    assert report["recovery_tick"] == [2, None]


def test_pbh_distinguishes_stabilizable_detectable_and_unstable_discarded_modes():
    from tools.analyze_modal_feasibility import analyze_modes

    A = np.diag([1.01, 0.5])
    B = np.array([[1.0], [0.0]])
    C = np.array([[1.0, 0.0]])
    feasible = analyze_modes(A, B, C)
    assert feasible["stabilizable"]
    assert feasible["detectable"]
    assert feasible["stage3_structural_precondition"]
    assert [mode["radius"] for mode in feasible["near_unit_modes"]] == [pytest.approx(1.01)]

    C_hidden_unstable = np.array([[0.0, 1.0]])
    hidden = analyze_modes(A, B, C_hidden_unstable)
    assert hidden["stabilizable"]
    assert not hidden["detectable"]
    assert any(mode["radius"] > 1.0 for mode in hidden["discarded_nonstable_modes"])


def test_uncontrollable_visible_mode_blocks_requested_output_radius():
    from tools.analyze_modal_feasibility import analyze_modes

    A = np.diag([1.001, 0.5])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])
    report = analyze_modes(A, B, C, target_radius=0.999)

    assert not report["stabilizable"]
    assert report["detectable"]
    assert not report["output_margin_structurally_possible"]
    assert report["blocking_uncontrollable_visible_modes"][0]["radius"] == pytest.approx(1.001)


def test_scaled_pbh_result_is_invariant_to_state_units():
    from tools.analyze_modal_feasibility import analyze_modes

    A = np.array([[0.8, 0.1], [0.0, 1.01]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0], [0.0, 1.0]])
    baseline = analyze_modes(A, B, C)
    scale = np.array([1e-4, 1e5])
    transformed_A = (A * scale[None, :]) / scale[:, None]
    transformed_B = B / scale[:, None]
    transformed_C = C * scale[None, :]
    transformed = analyze_modes(transformed_A, transformed_B, transformed_C, state_scale=1.0 / scale)

    assert [mode["category"] for mode in baseline["modes"]] == [
        mode["category"] for mode in transformed["modes"]]
    assert baseline["stabilizable"] == transformed["stabilizable"]
    assert baseline["detectable"] == transformed["detectable"]


def test_operating_point_analysis_uses_real_product_linearization():
    from tools.analyze_modal_feasibility import analyze_operating_point
    import plant_equations as O

    report = analyze_operating_point(O.BASE_PRODUCT, 70)
    assert report["product"] == O.BASE_PRODUCT
    assert report["tick"] == 70
    assert report["state_dimension"] == O.N_S
    assert report["input_dimension"] == O.N_X
    assert report["output_dimension"] == O.N_X
    assert len(report["modes"]) == O.N_S
    assert all("controllable" in mode and "observable" in mode for mode in report["modes"])


def test_modal_effort_reports_pbh_and_finite_horizon_rate_energy_for_near_unit_mode():
    from tools.stage3_feasibility import modal_effort

    report = modal_effort(np.array([[1.0001]]), np.array([[0.01]]), np.array([[1.0]]), horizon=20)

    assert len(report["near_unit_modes"]) == 1
    mode = report["near_unit_modes"][0]
    assert mode["radius"] >= 0.999
    assert mode["pbh_control_min_relative_singular_value"] > 0.0
    assert mode["pbh_observe_min_relative_singular_value"] > 0.0
    direction = mode["directions"][0]
    assert direction["min_energy_sum_du_squared"] >= 0.0
    assert direction["target_residual_norm"] < 1e-8


def test_minimum_energy_transfer_returns_a_terminal_reachability_witness():
    from tools.stage3_feasibility import minimum_energy_transfer

    transfer = minimum_energy_transfer(np.array([[0.9]]), np.array([[1.0]]), np.array([1.0]), horizon=4)

    assert transfer["reachability_rank"] == 1
    assert transfer["target_residual_norm"] < 1e-10
    assert transfer["input_energy_sum_du_squared"] > 0.0
    assert transfer["du_sequence"].shape == (4, 1)
    assert transfer["u_sequence"].shape == (4, 1)


def test_output_spectrum_allows_only_neutral_hidden_internal_modes():
    from tools.stage3_feasibility import _closed_loop_spectrum

    matrix = np.diag([0.9, 1.0])
    output = np.array([[1.0, 0.0]])
    report = _closed_loop_spectrum(matrix, output, rho_limit=0.999)

    assert report["output_visible_closed_loop_radius"] == pytest.approx(0.9)
    assert report["unobservable_internal_radius"] == pytest.approx(1.0)
    assert report["spectral_gate"]
    assert report["asymptotic_output_stability"]


def test_output_spectrum_ignores_roundoff_scale_projection_of_hidden_mode():
    from tools.stage3_feasibility import _closed_loop_spectrum

    report = _closed_loop_spectrum(np.diag([0.9, 1.0]), np.array([[1.0, 1e-14]]), 0.999)

    assert report["output_visible_closed_loop_radius"] == pytest.approx(0.9)
    assert report["unobservable_internal_radius"] == pytest.approx(1.0)
    assert report["spectral_gate"]


def test_output_spectrum_groups_repeated_poles_with_pbh_observability():
    from tools.stage3_feasibility import _closed_loop_spectrum

    report = _closed_loop_spectrum(np.diag([0.8, 1.0, 1.0]), np.array([[1.0, 0.0, 0.0]]), 0.999)

    neutral = next(mode for mode in report["near_unit_closed_loop_modes"] if mode["radius"] == pytest.approx(1.0))
    assert neutral["algebraic_multiplicity"] == 2
    assert neutral["pbh_observability_nullity"] == 2
    assert not neutral["output_visible"]
    assert report["output_visible_closed_loop_radius"] == pytest.approx(0.8)


def test_hidden_jordan_chain_at_unit_radius_is_not_bounded_neutral():
    from tools.stage3_feasibility import _closed_loop_spectrum

    matrix = np.array([[1.0, 1.0], [0.0, 1.0]])
    report = _closed_loop_spectrum(matrix, np.zeros((1, 2)), rho_limit=0.999)

    mode = report["near_unit_closed_loop_modes"][0]
    assert mode["algebraic_multiplicity"] == 2
    assert mode["eigenspace_dimension"] == 1
    assert mode["jordan_defect"] == 1
    assert not report["hidden_internal_bounded_neutrality"]
    assert not report["spectral_gate"]


def test_lqi_augmentation_pbh_reports_uncontrollable_unit_integrator():
    from tools.stage3_feasibility import _augmented_pbh_screen

    matrix = np.diag([1.0, 0.5])
    inputs = np.array([[0.0], [1.0]])
    output = np.array([[1.0, 0.0]])
    report = _augmented_pbh_screen(matrix, inputs, output, near_unit_radius=0.999)

    assert not report["stabilizable_for_discrete_dare"]
    assert len(report["near_unit_uncontrollable_modes"]) == 1
    assert report["near_unit_uncontrollable_modes"][0]["radius"] == pytest.approx(1.0)


def test_pid_frozen_time_matrix_includes_integral_and_command_increment_states():
    from tools.stage3_feasibility import _pid_closed_loop

    matrix, output, command, increment = _pid_closed_loop(
        np.array([[0.8]]), np.array([[-0.1]]), np.array([[1.0]]),
        np.array([2.0]), np.array([0.5]), np.array([0.25]))

    assert matrix.shape == (4, 4)
    assert np.allclose(matrix[0], [0.575, -0.1, 0.025, 0.0])
    assert np.allclose(matrix[1], [0.5, 1.0, 0.0, 0.0])
    assert np.allclose(matrix[2], [1.0, 0.0, 0.0, 0.0])
    assert np.allclose(matrix[3], [2.25, 1.0, -0.25, 0.0])
    assert np.allclose(output, [[1.0, 0.0, 0.0, 0.0]])
    assert np.allclose(command, [[2.25, 1.0, -0.25, 0.0]])
    assert np.allclose(increment, [[2.25, 1.0, -0.25, -1.0]])


def test_near_unit_effort_reports_u_and_du_limits_and_causing_mode():
    from tools.stage3_feasibility import _closed_loop_modal_effort

    report = _closed_loop_modal_effort(np.array([[0.9995]]), np.array([[1.0]]),
                                       np.array([[2.0]]), np.array([[0.5]]),
                                       horizon=3, u_limit=1.0, du_limit=1.0)

    assert report["peak_abs_u"] == pytest.approx(2.0)
    assert report["peak_u_to_limit"] == pytest.approx(2.0)
    assert not report["u_gate"]
    assert report["peak_abs_du"] == pytest.approx(0.5)
    assert report["du_gate"]
    assert report["max_peak_u_mode"]["radius"] == pytest.approx(0.9995)


def test_mpc_active_branch_linearization_restores_deadband(monkeypatch):
    import ode_regulators as regulators
    from tools.stage3_feasibility import _MPC_CACHE, _mpc_closed_loop

    class LinearMPCStub:
        def reset(self, batch):
            self.dS = np.zeros((batch, 1))
            self.d = np.zeros((batch, 1))
            self.u = np.zeros((batch, 1))

        def act(self, measured, tick):
            self.d = self.d + measured - 0.5
            self.dS = self.dS + self.d
            self.u = 0.2 * (measured - 0.5)
            return self.u

    monkeypatch.setitem(_MPC_CACHE, "unit-test-product", LinearMPCStub())
    deadband = regulators.DB
    matrix, output, command, increment = _mpc_closed_loop(
        np.array([[0.9]]), np.array([[-0.1]]), np.array([[1.0]]), "unit-test-product", 0)

    assert matrix.shape == (4, 4)
    assert output.shape == (1, 4)
    assert command.shape == increment.shape == (1, 4)
    assert np.isfinite(matrix).all() and np.isfinite(command).all()
    assert regulators.DB == deadband


def test_rosenbrock_full_rank_and_uncontrollable_visible_unit_mode():
    from tools.analyze_rosenbrock import analyze_rosenbrock

    reachable = analyze_rosenbrock(np.array([[0.5]]), np.array([[1.0]]), np.array([[1.0]]))
    assert reachable["rosenbrock_full_rank"]
    assert reachable["dc_output_subset_test"]["all_outputs_pass_rosenbrock_servo_rank_test"]

    blocked = analyze_rosenbrock(np.array([[1.0]]), np.array([[0.0]]), np.array([[1.0]]))
    assert blocked["rosenbrock_rank"] == 1
    assert blocked["rosenbrock_rank_deficiency"] == 1
    assert blocked["unit_mode_pbh"]["pbh_controllability_rank"] == 0
    assert blocked["unit_mode_pbh"]["unit_eigenspace_output_visible_dimension"] == 1
    assert all(np.isfinite(mode["pbh_control_min_relative_singular_value"])
               and np.isfinite(mode["pbh_observe_min_relative_singular_value"])
               for mode in blocked["near_unit_modes"])
    assert not blocked["dc_output_subset_test"]["all_outputs_pass_rosenbrock_servo_rank_test"]
    assert blocked["right_null_directions"][0]["dominant_input_components"][0]["name"] == "u1"
    assert blocked["left_null_directions"][0]["dominant_state_balance_components"][0]["name"] == "VB_turning"
    assert blocked["left_null_directions"][0]["dominant_output_constraint_components"] == []


def test_rosenbrock_subset_search_finds_independent_trackable_output():
    from tools.analyze_rosenbrock import analyze_rosenbrock

    A = np.array([[0.5]])
    B = np.array([[1.0]])
    C = np.array([[1.0], [1.0]])
    report = analyze_rosenbrock(A, B, C)

    assert report["dc_output_subset_test"]["maximum_outputs_passing_rosenbrock_servo_rank_test"] == 1
    assert len(report["dc_output_subset_test"]["maximum_integral_action_candidate_subsets"]) == 2
    assert not report["dc_output_subset_test"]["all_outputs_pass_rosenbrock_servo_rank_test"]


def test_rosenbrock_unit_eigenspace_does_not_absorb_nearby_drift_mode():
    from tools.analyze_rosenbrock import analyze_rosenbrock

    report = analyze_rosenbrock(np.diag([1.0, 1.000007]), np.eye(2), np.eye(2), unit_tolerance=1e-7)

    assert report["unit_mode_pbh"]["unit_eigenspace_algebraic_multiplicity_within_tolerance"] == 1
    assert report["unit_mode_pbh"]["unit_eigenspace_geometric_dimension"] == 1
    assert report["unit_mode_pbh"]["unit_eigenspace_controllable_dimension"] == 1
    assert report["unit_mode_pbh"]["unit_eigenspace_output_visible_dimension"] == 1


def test_real_plant_rosenbrock_report_includes_unit_mode_and_static_output_tests():
    from tools.analyze_rosenbrock import analyze_operating_point
    import plant_equations as O

    report = analyze_operating_point(O.BASE_PRODUCT, 40)

    assert report["scaled_rosenbrock_matrix_shape"] == [25, 25]
    assert len(report["singular_values_descending"]) == 25
    assert report["left_nullspace_dimension"] == report["right_nullspace_dimension"]
    assert report["rank_at_relative_tolerances"]["1e-09"] == 23
    assert report["rank_at_relative_tolerances"]["1e-08"] == 23
    assert report["generic_rosenbrock_rank_lower_bound"] == 25
    assert report["z1_rank_drop_vs_generic_sampled_max"] == 2
    assert "unit_mode_pbh" in report
    assert "maximum_integral_action_candidate_subsets" in report["dc_output_subset_test"]
