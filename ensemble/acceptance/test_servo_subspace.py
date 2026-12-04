import numpy as np
import pytest


def test_bounded_dc_fit_reports_output_residual_and_command_for_duplicate_outputs():
    from tools.servo_subspace_feasibility import _bounded_output_fit

    result = _bounded_output_fit(
        np.array([[0.5]]), np.array([[1.0]]), np.ones((8, 1)),
        np.array([[1.0]]), np.zeros((8, 1)), np.array([1.0]), tuple(range(8)), u_limit=1.0)

    assert result["equilibrium_exists"]
    assert result["bounded_equilibrium_exists"]
    assert result["bounded_input_state_equilibrium_exists"]
    assert result["bounded_min_output_norm"] < 1e-8
    assert result["bounded_peak_abs_u"] == pytest.approx(1.0)
    assert np.allclose(result["bounded_output_residual_all_channels"], 0.0, atol=1e-8)


def test_six_output_lqi_augmentation_has_only_six_integrator_states():
    from tools.stage3_feasibility import _lqi_augmented_plant

    A, B, C = np.diag([0.8, 0.7]), np.eye(2), np.eye(2)
    full_A, _ = _lqi_augmented_plant(A, B, C)
    reduced_A, reduced_B = _lqi_augmented_plant(A, B, C, integral_indices=[0])

    assert full_A.shape == (6, 6)
    assert reduced_A.shape == (5, 5)
    assert reduced_B.shape == (5, 2)
    assert np.allclose(reduced_A[-1, :2], [1.0, 0.0])


def test_pid_mask_removes_disabled_integral_state_instead_of_leaving_a_unit_pole():
    from tools.stage3_feasibility import _pid_closed_loop

    matrix, _, _, _ = _pid_closed_loop(
        np.array([[0.8]]), np.array([[0.1, 0.2]]), np.ones((2, 1)),
        np.array([1.0, 1.0]), np.array([0.2, 0.2]), np.zeros(2), integral_mask=[1.0, 0.0])

    disabled_integral_row = matrix[2]
    assert np.allclose(disabled_integral_row, 0.0)


def test_cnn_command_accumulator_mask_removes_x3_x6_unit_command_poles():
    import freq_analysis as FA
    from config import N_PARAMS

    mask = np.ones(N_PARAMS)
    mask[[2, 5]] = 0.0
    A = np.array([[0.8]])
    B = np.zeros((1, N_PARAMS))
    C = np.ones((N_PARAMS, 1))
    taps = np.zeros((N_PARAMS, 1))

    full = FA.closed_loop_matrix(A, B, C, taps)
    masked = FA.closed_loop_matrix(A, B, C, taps, command_integrator_mask=mask)

    assert np.count_nonzero(np.isclose(np.linalg.eigvals(full), 1.0)) == N_PARAMS
    assert np.count_nonzero(np.isclose(np.linalg.eigvals(masked), 1.0)) == N_PARAMS - 2
    assert np.count_nonzero(np.isclose(np.linalg.eigvals(masked), 0.0)) == 2


def test_mpc_disturbance_integrators_can_be_disabled_per_output():
    from config import N_PARAMS
    from ode_regulators import MPC

    mpc = MPC.__new__(MPC)
    mpc.alpha, mpc.r = 0.5, 0.4
    mpc.integral_mask = np.ones(N_PARAMS)
    mpc.integral_mask[[2, 5]] = 0.0
    mpc.d = np.zeros((1, N_PARAMS))
    mpc.dS = np.zeros((1, 1))
    mpc.u = np.zeros((1, N_PARAMS))
    mpc.A = [np.array([[0.8]])]
    mpc.Bm = [np.ones((1, N_PARAMS)) * 0.01]
    mpc.C = [np.ones((N_PARAMS, 1))]
    mpc.Gam = [np.zeros((N_PARAMS, 1, 1))]
    mpc.F = [np.zeros((N_PARAMS, 1, 1))]
    mpc.Hinv = [np.ones((N_PARAMS, 1, 1))]
    mpc.H = [np.ones((N_PARAMS, 1, 1))]
    mpc.step = [np.ones(N_PARAMS)]

    mpc.act(np.full((1, N_PARAMS), 0.8), t=0)

    assert np.all(mpc.d[:, [2, 5]] == 0.0)
    assert np.all(mpc.d[:, [0, 1, 3, 4, 6, 7]] != 0.0)


def test_servo_report_summary_keeps_scenario_residuals_and_reduced_lqi_gates_separate():
    from tools.summarize_servo_subspace import summarize_report

    outputs = {
        "bounded_min_output_norm": 2.0,
        "bounded_residual_x3": -2.0,
        "bounded_residual_x6": 0.25,
        "bounded_state_deviation_peak_scaled": 4.0,
        "bounded_peak_abs_u": 0.8,
        "bounded_equilibrium_exists": True,
        "bounded_input_state_equilibrium_exists": True,
    }
    lqi = {
        "lqi_augmented_pair_stabilizable_for_dare": True,
        "stages": {
            "1_unconstrained_output_radius": {
                "passes_rho_lt_1": True,
                "passes_rho_lt_limit": False,
                "best_candidate": {"output_visible_closed_loop_radius": 0.9995, "u_gate": True,
                                   "du_gate": True, "peak_abs_u": 0.8, "peak_abs_du": 0.02},
            },
            "2_add_absolute_u_limit": {"passes": False},
            "3_add_incremental_du_limit": {"passes": False},
        },
    }
    case = {
        "product_key": "shaft",
        "tick": 40,
        "static_scenario_feasibility": {
            "six_output_rosenbrock": {"full_row_rank": True, "condition_number_nonzero_singular_values": 12.0},
            "scenarios": [{"scenario": "S1", "all_eight_outputs": outputs,
                           "six_independent_outputs": outputs}],
        },
        "lqi_six_output_integrals": lqi,
        "pid_integrators_disabled_on_x3_x6": {"output_visible_closed_loop_radius": 1.01},
        "mpc_integrators_disabled_on_x3_x6": {"output_visible_closed_loop_radius": 0.99},
        "cnn_accumulators_disabled_on_x3_x6": {
            "available": True, "output_visible_closed_loop_radius": 1.02,
            "linearization": "active unsaturated branch",
        },
    }
    summary = summarize_report({"cases": [case], "products": ["shaft"], "ticks": [40],
                                "thresholds_unchanged": {"rho_limit": 0.999}})

    assert summary["six_output_rosenbrock_full_row_rank_cases"] == 1
    assert summary["scenarios"]["S1"]["all_eight_minimum_residual_norm"] == {"min": 2.0, "max": 2.0}
    assert summary["scenarios"]["S1"]["six_output_unregulated_x3_residual"] == {"min": -2.0, "max": -2.0}
    assert summary["reduced_lqi"]["output_asymptotically_stable_cases_rho_lt_1"] == 1
    assert summary["reduced_lqi"]["output_radius_cases_below_limit"] == 0
    assert summary["reduced_lqi"]["best_output_stable_candidate_u_gate_cases"] == 1
    assert summary["reduced_lqi"]["best_output_stable_candidate_du_gate_cases"] == 1
    assert summary["reduced_lqi"]["cases_passing_rho_then_abs_u"] == 0
    assert summary["controllers_with_x3_x6_integrators_disabled"]["PID"]["cases_rho_lt_1"] == 0
