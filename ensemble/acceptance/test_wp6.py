"""
Приёмочные тесты для WP6 — GUI.
"""
import re
from pathlib import Path


def test_no_without_controller():
    src = Path("gui/main_window.py").read_text(encoding="utf-8")
    assert "no_ctrl_check" not in src, "чекбокс «Без регулятора» не убран"
    assert 'MODE_LABELS[\'none\']' not in src


def test_nomenclature_present():
    src = Path("gui/main_window.py").read_text(encoding="utf-8")
    assert "номенклатур" in src.lower() or "nomenclature" in src.lower()
    assert Path("gui/nomenclature.py").exists()


def test_three_charts():
    src = Path("gui/plots.py").read_text(encoding="utf-8")
    for name in ("PID", "MPC"):
        assert name in src, f"нет графика для {name}"
    assert "RL" in src or "cnn" in src.lower() or "CNN" in src
    assert "X_star" in src and "reference.H" in src
    assert "x*(t)" in src


def test_afc_tab():
    src = Path("gui/main_window.py").read_text(encoding="utf-8")
    assert "АФХ" in src or "afc" in src.lower()
    assert Path("gui/afc_bode.py").exists()


def test_bode_tab():
    src = Path("gui/main_window.py").read_text(encoding="utf-8")
    assert "Боде" in src or "bode" in src.lower()


def test_ahp_only_in_visualization():
    training_files = ["rl_core_ode.py", "rl_env.py", "rl_trainer.py", "rl_control.py", "experiment.py"]
    for f in training_files:
        p = Path(f)
        if not p.exists(): continue
        src = p.read_text(encoding="utf-8")
        assert not re.search(r"ahp|МАИ|Saaty|supercrit", src, re.I), f"{f}: МАИ в обучении"


def test_ahp_weights_module():
    assert Path("gui/ahp_weights.py").exists()
    import gui.ahp_weights as a
    funcs = [n for n in dir(a) if not n.startswith("_")]
    assert any("weight" in f.lower() or "ahp" in f.lower() for f in funcs)


def test_time_varying_weights():
    src = Path("gui/ahp_weights.py").read_text(encoding="utf-8")
    assert re.search(r"def \w+\([^)]*t[^)]*\)", src), "нет функции, зависящей от времени"


def test_gui_scenario_choices_include_physical_furnace_cases():
    from gui.simulation import available_scenarios, scenario_profile, scenario_start
    from ode_scenarios import REPORT_ONLY_SCENARIOS, SCENARIOS

    choices = dict(available_scenarios())
    assert all(key in choices for key in ("S1", "S2", "S3", "S4", "S5", "T6", "T11", "T12"))
    assert REPORT_ONLY_SCENARIOS == frozenset({'S5'})
    assert 'report-only' in choices['S5'].lower()
    assert all(scenario_profile(key, 1.0).shape[2] == 8 for key in ("T6", "T11", "T12"))
    assert scenario_start("T6") == 41
    assert scenario_start("T1") == 55
    assert scenario_start("S5") == 45
    assert tuple(key for key in ('S1', 'S2', 'S3') if key in SCENARIOS) == ('S1', 'S2', 'S3')
    source = Path("gui/main_window.py").read_text(encoding="utf-8")
    assert "available_scenarios()" in source


def test_requirements_traceability_records_negative_and_unverified_outcomes():
    source = Path('docs/REQUIREMENTS_TRACEABILITY.md').read_text(encoding='utf-8')
    for requirement in ('1.docx', 'validation H2', 'CUDA runtime',
                        'не откалибрована', 'Реальные испытания не разрешены'):
        assert requirement in source
    for evidence in ('controller_api.py', 'tools/replay_log.py',
                     'docs/STAGE4_A1_RESULT.md', 'docs/REAL_EQUIPMENT_ROADMAP.md'):
        assert evidence in source


def test_rpms_indicator_uses_rl_result_only():
    from gui.rpms_indicator import select_rl_result

    rl, pid, mpc = object(), object(), object()
    assert select_rl_result({"rl": rl, "pid": pid, "mpc": mpc}) is rl
    assert select_rl_result({"pid": pid, "mpc": mpc}) is None
    assert select_rl_result({}) is None


def test_dynamic_weights_are_used_for_gui_k():
    import numpy as np

    from config import N_PARAMS, T_TOTAL
    from gui.ahp_weights import weighted_k, weights_trajectory

    values = np.zeros((T_TOTAL, N_PARAMS))
    values[:, 0] = 1.0
    result = weighted_k(values)
    weights = weights_trajectory(T_TOTAL, N_PARAMS)
    assert np.allclose(result, weights[:, 0])
    assert not np.isclose(result[0], result[-1])

    gui = Path("gui/simulation.py").read_text(encoding="utf-8")
    closed_loop = Path("closed_loop.py").read_text(encoding="utf-8")
    assert "K = weighted_k(N)" in gui
    assert "K = weighted_k(N)" in closed_loop


def test_plot_sources_are_explicit_and_missing_rl_is_not_substituted():
    src = Path("gui/plots.py").read_text(encoding="utf-8")

    assert "uᵢ(t), CNN/RL" in src
    assert "Nᵢ(t), CNN/RL" in src
    assert "Нет данных CNN/RL" in src
    assert "label=MODE_STYLE[mode][0]" in src
    assert "self._series.append((line, t, rl_result.N[:, i]))" in src


def test_ahp_profile_tracks_real_process_transitions_and_reports_consistency():
    import numpy as np

    from config import N_PARAMS, T_TOTAL
    from gui.ahp_weights import _stage_weights, ahp_stage_reports, weights_trajectory
    import plant_equations as O

    weights = weights_trajectory(T_TOTAL, N_PARAMS)
    reports = ahp_stage_reports(N_PARAMS)

    assert [row["tick"] for row in reports] == [0, O.T_QUENCH, O.T_RAMP, max(O.T_SWITCH)]
    assert [row["stage"] for row in reports] == ["rough", "quench", "turn_finish", "mill_finish"]
    assert np.allclose(weights[0], _stage_weights("rough", N_PARAMS))
    assert np.allclose(weights[int(O.T_QUENCH) + 6], _stage_weights("quench", N_PARAMS))
    assert np.allclose(weights[int(O.T_RAMP) + 3], _stage_weights("turn_finish", N_PARAMS))
    assert np.allclose(weights[int(max(O.T_SWITCH)) + 3], _stage_weights("mill_finish", N_PARAMS))
    assert len({tuple(np.round(weights[tick], 8)) for tick in (0, 31, 73, 88)}) == 4
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.isfinite(weights).all()
    assert all(row["consistent"] and row["CR"] < 0.1 for row in reports)


def test_noiseless_s4_k_stays_in_band_for_every_product_and_tick():
    import numpy as np

    from config import DELTA, G, N_PARAMS, T_TOTAL
    import plant_equations as O
    from gui.ahp_weights import weighted_k
    from plant_batch import PlantBatch

    products = list(O.PRODUCTS)
    params = [O.product_params(product, 1) for product in products]
    P = {key: np.concatenate([item[key] for item in params]) for key in params[0]}
    D = np.zeros((len(products), T_TOTAL, N_PARAMS))
    noise = np.zeros_like(D)
    env = PlantBatch(P, D, noise)
    zero_u = np.zeros((len(products), N_PARAMS))

    for _ in range(T_TOTAL - 1):
        env.step(zero_u)

    K = weighted_k(env.N)
    assert K.shape == (len(products), T_TOTAL)
    assert np.all(K >= G - DELTA)
    assert np.all(K <= G + DELTA)


def test_k_statistics_reports_noise_excursions_without_changing_limits():
    import numpy as np

    from config import DELTA, G
    from tools.validate_k import k_statistics

    values = np.array([G, G + DELTA, G + DELTA + 0.01, G - DELTA - 0.02])
    stats = k_statistics(values)

    assert stats['samples'] == 4
    assert stats['outside'] == 2
    assert np.isclose(stats['outside_fraction'], 0.5)
    assert np.isclose(stats['p95_abs_error'], np.quantile(np.abs(values - G), 0.95))
    assert np.isclose(stats['p99_abs_error'], np.quantile(np.abs(values - G), 0.99))


def test_episode_k_gate_uses_wilson_upper_bound_not_per_tick_fraction():
    import numpy as np
    import pytest

    from config import DELTA, G
    from tools.validate_k import episode_k_statistics, noiseless_k_reference, wilson_interval

    assert wilson_interval(0, 100)[1] == pytest.approx(0.02633, abs=1e-4)
    values = np.full((100, 20), G)
    values[0, 0] = G + DELTA + 0.01
    stats = episode_k_statistics(values)

    assert stats['episodes_with_any_excursion'] == 1
    assert stats['episode_exit_fraction'] == 0.01
    assert stats['tick_exit_fraction'] == 0.0005
    assert stats['wilson_95_one_sided']['upper'] <= 0.05
    assert stats['passes_5_percent_gate']
    reference = noiseless_k_reference(np.full((1, 140), G))
    assert reference['passes_noiseless_reference']
    assert 'passes_5_percent_gate' not in reference
    assert 'wilson_95_one_sided' not in reference


def test_switch_acceptance_requires_sustained_true_output_recovery_and_k_gate():
    import numpy as np

    from config import DELTA, G, N_PARAMS
    from tools.validate_k import product_switch_statistics

    y_true = np.zeros((100, 20, N_PARAMS))
    measured_k = np.full((100, 20), G)
    true_k = np.full((100, 20), G)
    commands = np.zeros_like(y_true)
    y_true[-2:, -1, 0] = DELTA + 0.01
    measured_k[-2:, -1] = G + DELTA + 0.01
    true_k[-2:, -1] = G + DELTA + 0.01

    report = product_switch_statistics(y_true, measured_k, true_k, commands, switch_tick=2)

    assert report['output_recovery']['episodes_recovered_and_stayed_in_band'] == 98
    assert report['output_recovery']['recovery_tick_from_episode_start'][0] == 2
    assert report['measured_K_after_switch']['episodes_with_any_excursion'] == 2
    assert not report['passes_switch_gate']


def test_iae_reduction_is_relative_to_pid_and_handles_zero_reference():
    import closed_loop as CL

    assert CL.reduction_percent(2.0, 1.0) == 50.0
    assert CL.reduction_percent(0.0, 1.0) is None
    assert CL.reduction_percent(1e-20, 1.0) is None


def test_pid_profiles_persist_per_product_without_retuning(tmp_path, monkeypatch):
    import json

    import numpy as np

    import closed_loop as CL

    profile_path = tmp_path / 'pid_profiles.json'
    monkeypatch.setattr(CL, 'PID_PROFILES_PATH', str(profile_path), raising=False)
    tuned = []

    def fake_tune(product):
        tuned.append(product)
        value = float(len(tuned))
        return CL.R.PID(np.full(8, value), np.full(8, value / 10), np.zeros(8))

    monkeypatch.setattr(CL.R, 'tune_pid', fake_tune)
    flange = CL._pid_for_product('Фланец Ø80, сталь 40Х')
    flange_again = CL._pid_for_product('Фланец Ø80, сталь 40Х')
    housing = CL._pid_for_product('Корпус, сталь 20')

    assert tuned == ['Фланец Ø80, сталь 40Х', 'Корпус, сталь 20']
    assert np.array_equal(flange.kp, flange_again.kp)
    assert not np.array_equal(flange.kp, housing.kp)
    saved = json.loads(profile_path.read_text(encoding='utf-8'))
    assert set(saved['products']) == {'Фланец Ø80, сталь 40Х', 'Корпус, сталь 20'}


def test_experiment_compares_rl_to_pid_on_identical_noise(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    import closed_loop as CL
    import experiment as EX
    import rl_core
    from config import N_PARAMS, T_TOTAL

    pid, mpc, rl = object(), object(), object()
    monkeypatch.setattr(CL, 'regulators', lambda product: {'pid': pid, 'mpc': mpc})
    monkeypatch.setattr(rl_core, 'RLRegulator', lambda ac: rl)
    monkeypatch.setattr(EX, 'N_REAL', 2)
    calls = []

    def fake_batch(product, disturbance, noise, regulator):
        calls.append((regulator, noise.copy()))
        error = {None: 0.3, pid: 0.2, mpc: 0.15, rl: 0.1}[regulator]
        return (np.full((len(noise), T_TOTAL), error),
                np.zeros((len(noise), T_TOTAL, N_PARAMS)),
                np.full((len(noise), T_TOTAL, N_PARAMS), 0.5))

    monkeypatch.setattr(EX, '_batch', fake_batch)
    frame, _ = EX.run_full_experiment(SimpleNamespace(ac=object()))

    assert {'Ts_PID, тактов', 'Ts_MPC, тактов', 'Ts_RL, тактов', 'IAE_PID', 'IAE_MPC', 'IAE_RL',
            'Снижение IAE относительно PID, %', 'Снижение IAE относительно MPC, %',
            'IAE без регулятора (справочно)'} <= set(frame.columns)
    assert frame.iloc[0]['IAE_PID'] > frame.iloc[0]['IAE_RL']
    assert frame.iloc[0]['Снижение IAE относительно PID, %'] == 50.0
    assert frame.iloc[0]['IAE_MPC'] > frame.iloc[0]['IAE_RL']
    assert frame.iloc[0]['Снижение IAE относительно MPC, %'] == 33.3
    for offset in range(0, 12, 4):
        assert [calls[offset + i][0] for i in range(4)] == [None, pid, mpc, rl]
        assert all(np.array_equal(calls[offset][1], calls[offset + i][1]) for i in range(1, 4))


def test_gui_metric_tables_include_mpc_and_both_iae_references():
    source = Path("gui/main_window.py").read_text(encoding="utf-8")

    assert '"Показатель", "PID с вала (fixed)", "PID изделия (retuned)"' in source
    assert '"IAE_PID", "IAE_MPC", "IAE_RL"' in source
    assert "Снижение IAE RL относительно MPC" in source
    assert "Диагностическое закрытие IAE-разрыва" in source
    assert "один прогон, не acceptance" in source


def test_det_i_plus_l_tab_is_labeled_as_generalized_nyquist():
    main_source = Path("gui/main_window.py").read_text(encoding="utf-8")
    plot_source = Path("gui/afc_bode.py").read_text(encoding="utf-8")

    assert "Обобщённый Найквист det(I+L)" in main_source
    assert "Обобщённый критерий Найквиста" in plot_source
    assert "не классический скалярный критерий Михайлова" not in plot_source


def test_classical_mikhailov_has_a_separate_gui_tab():
    main_source = Path('gui/main_window.py').read_text(encoding='utf-8')
    check_source = Path('check_gui.py').read_text(encoding='utf-8')
    validator_source = Path('tools/validate_graphs.py').read_text(encoding='utf-8')

    assert 'MikhailovPlot' in main_source
    assert 'self.tabs.addTab(self._build_mikhailov_tab(), "Михайлов")' in main_source
    assert 'Обобщённый Найквист det(I+L)' in main_source
    assert 'Михайлов' in check_source
    assert 'mikhailov_active' in validator_source
    assert 'delta_arg=' in validator_source


def test_gui_pid_and_rl_simulations_share_identical_noise(monkeypatch):
    import numpy as np

    import closed_loop as CL
    from gui.simulation import simulate_all

    class ZeroController:
        def reset(self, batch):
            pass

        def act(self, values, t=0):
            return np.zeros_like(values)

    zero = ZeroController()
    monkeypatch.setattr(CL, 'regulators', lambda product: {'pid': zero, 'mpc': zero})
    simulate_batch = CL.simulate_batch
    noise_runs = []

    def capture_noise(product, disturbance, noise, regulator=None, P=None, **kwargs):
        noise_runs.append((noise.copy(), kwargs.get('product_switch'), kwargs.get('regulator_factory')))
        return simulate_batch(product, disturbance, noise, regulator, P, **kwargs)

    monkeypatch.setattr(CL, 'simulate_batch', capture_noise)
    controller = type('Controller', (), {'regulator': lambda self: zero})()
    results = simulate_all('S4', 37, 1.0, 'shaft', controller, 'flange', 70)

    assert set(results) == {'none', 'pid_shaft_fixed', 'pid', 'mpc', 'rl'}
    assert len(noise_runs) == 5
    assert all(np.array_equal(noise_runs[0][0], row[0]) for row in noise_runs[1:])
    assert all(row[1] == (70, 'Фланец Ø80, сталь 40Х') for row in noise_runs)
    assert noise_runs[0][2] is None and noise_runs[4][2] is None
    assert all(results[key].switch_tick == 70 for key in results)
    assert all(results[key].product_schedule == ('Вал Ø32, сталь 45', 'Фланец Ø80, сталь 40Х')
               for key in results)


def test_plant_product_switch_preserves_state_and_rebases_nominal_profile():
    import numpy as np

    import plant_equations as O
    from config import N_PARAMS, T_TOTAL
    from plant_batch import PlantBatch

    disturbance = np.zeros((1, T_TOTAL, N_PARAMS))
    env = PlantBatch(O.product_params(O.BASE_PRODUCT, 1), disturbance, np.zeros_like(disturbance))
    zero = np.zeros((1, N_PARAMS))
    for _ in range(70):
        env.step(zero)
    state_before = env.S.copy()
    old_reference = env.x_star[:, 70:].copy()

    env.switch_product(O.product_params('Фланец Ø80, сталь 40Х', 1))

    assert env.t == 70
    assert np.array_equal(env.S, state_before)
    assert np.array_equal(env.S_star[:, 70], state_before)
    assert np.allclose(env.Y_TRUE[:, 70], 0.0, atol=1e-12)
    assert np.allclose(env.N[:, 70], 0.5, atol=1e-12)
    assert not np.allclose(env.x_star[:, 70:], old_reference)
    env.step(zero)
    assert np.isfinite(env.S).all()


def test_frozen_regulator_is_not_reset_during_product_switch():
    import numpy as np

    import closed_loop as CL
    import plant_equations as O
    from config import N_PARAMS, T_TOTAL

    class FrozenRegulator:
        def __init__(self):
            self.reset_calls = 0

        def reset(self, batch):
            self.reset_calls += 1
            self.batch = batch

        def act(self, values, tick):
            return np.zeros_like(values)

    disturbance = np.zeros((1, T_TOTAL, N_PARAMS))
    noise = np.zeros_like(disturbance)
    regulator = FrozenRegulator()
    CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, regulator,
                      product_switch=(int(O.T_RAMP), 'Фланец Ø80, сталь 40Х'))

    assert regulator.reset_calls == 1


def test_gui_exposes_switch_controls_and_marks_switch_on_plot():
    main_source = Path('gui/main_window.py').read_text(encoding='utf-8')
    plot_source = Path('gui/plots.py').read_text(encoding='utf-8')

    assert 'Смена изделия в этом прогоне' in main_source
    assert 'Следующее изделие' in main_source and 'Такт смены' in main_source
    assert 'Смена изделия' in plot_source
    assert 'product_schedule' in plot_source


def test_simulation_and_experiment_tables_name_pid_rl_and_reference_columns():
    main_window = Path('gui/main_window.py').read_text(encoding='utf-8')
    experiment = Path('experiment.py').read_text(encoding='utf-8')

    assert '"Показатель", "PID с вала (fixed)", "PID изделия (retuned)"' in main_window
    assert 'reduction_percent(pid.iae, rl.iae)' in main_window
    assert 'Диагностическое закрытие IAE-разрыва' in main_window
    assert "'IAE_PID'" in experiment and "'IAE_RL'" in experiment
    assert 'Снижение IAE относительно PID, %' in experiment
    assert 'IAE без регулятора (справочно)' in experiment


def test_gui_nomenclature_matches_every_active_plant_product():
    import plant_equations as O
    from gui.nomenclature import NOMENCLATURE, PRODUCT_OF

    assert set(PRODUCT_OF.values()) == set(O.PRODUCTS)
    assert {item['key'] for item in NOMENCLATURE} == set(PRODUCT_OF)
    assert len({item['name'] for item in NOMENCLATURE}) == len(NOMENCLATURE)


def test_nomenclature_models_have_distinct_nominal_response_and_new_profile_is_inside_dr():
    import numpy as np

    import plant_equations as O
    from config import T_TOTAL

    products = list(O.PRODUCTS)
    params = [O.product_params(product, 1) for product in products]
    P = {key: np.concatenate([item[key] for item in params]) for key in params[0]}
    response = O.nominal_program(P, T_TOTAL)
    base = O.product_params(O.BASE_PRODUCT, 1)
    flange = O.product_params('Фланец Ø80, сталь 40Х', 1)
    housing = O.product_params('Корпус, сталь 20', 1)
    axis = O.product_params('Ось Ø60, сталь 45', 1)
    new = O.product_params(O.NEW_PRODUCT, 1)
    assert np.allclose(flange['j'] / base['j'], 0.70)
    assert np.allclose(housing['j'] / base['j'], 1.50)
    assert np.allclose(axis['kc'] / base['kc'], 1.05)
    assert np.allclose(new['kw'] / base['kw'], 1.30)
    for left in range(len(products)):
        for right in range(left + 1, len(products)):
            assert np.max(np.abs(response[left] - response[right])) > 1e-6

    for key in O.RANDOMIZED:
        lo, hi = (O.DR_RANGE['j'] if key == 'j' else
                  O.DR_RANGE['authority'] if key in O.AUTH else O.DR_RANGE['default'])
        ratio = new[key] / base[key]
        assert np.all((ratio >= lo) & (ratio <= hi)), key
    ratio_ta = new['Ta'] / base['Ta']
    assert np.all((ratio_ta >= 0.98) & (ratio_ta <= 1.04))


def test_ahp_stage_matrices_are_reciprocal_and_consistent():
    import numpy as np

    import gui.ahp_weights as ahp

    for stage in ("rough", "quench", "turn_finish", "mill_finish"):
        matrix = ahp._stage_matrix(stage)
        weights, _, cr, _ = ahp.ahp_weights(matrix)
        assert np.allclose(np.diag(matrix), 1.0)
        assert np.allclose(matrix * matrix.T, 1.0)
        assert np.isclose(weights.sum(), 1.0)
        assert cr < ahp.CR_LIMIT

    with np.testing.assert_raises(ValueError):
        ahp.ahp_weights([[1.0, 3.0], [1.0, 1.0]])


def test_frequency_analysis_uses_window_fir_and_previous_command_state():
    import numpy as np

    import freq_analysis as FA
    from config import N_PARAMS

    taps = np.zeros((N_PARAMS, 3))
    taps[0, -1] = 0.5
    u_prev_jac = np.zeros((N_PARAMS, N_PARAMS))
    u_prev_jac[0, 0] = -0.2
    omega = np.array([0.7])
    response = FA.controller_response(taps, omega, u_prev_jac=u_prev_jac)
    expected = (0.5 * FA.FEATURE_PER_Y
                / (1.0 - 0.8 * np.exp(-1j * omega[0])))

    assert np.isclose(response[0, 0, 0], expected)

    src = Path("freq_analysis.py").read_text(encoding="utf-8")
    assert "fir_du_dfeature" in src
    assert "command_state" in src
    assert "closed_loop_poles" in src
    gui = Path("gui/afc_bode.py").read_text(encoding="utf-8")
    assert "cnn_linear.json" not in gui
    assert "Kc_i" not in gui


def test_frequency_verdict_text_uses_poles_and_states_local_scope():
    import numpy as np
    from gui.afc_bode import FrequencyResponseBase

    view = object.__new__(FrequencyResponseBase)
    view._freq_error = None
    view._fir_meta = {
        'deadzone_active': [False] * 8,
        'fir_at_operating_point': np.zeros((8, 4)).tolist(),
        'du_du_prev_at_operating_point': np.zeros((8, 8)).tolist(),
    }
    expected = ((0.98, 'локально устойчива'), (1.0, 'выходная система на границе'),
                (1.02, 'локально неустойчива'))
    for radius, label in expected:
        view._analysis = {'spectral_radius': radius, 'tick': 77,
                          'internal_stability': 'marginal', 'internal_spectral_radius': 1.0,
                          'full_spectral_radius': max(radius, 1.0),
                          'stability': 'stable' if radius < 0.99 else
                          'marginal' if radius < 1.01 else 'unstable',
                          'point_stability': 'marginal', 'point_spectral_radius': 1.0,
                          'point_internal_stability': 'marginal',
                          'point_internal_spectral_radius': 1.0,
                          'accepted': False}
        text = view._status_text('shaft', 'Найквист', winding=0)
        assert label in text
        assert f'ρ_out={radius:.6f}' in text
        assert 'Точная точка deadzone: marginal' in text
        assert 'Deadzone подавляет все локальные производные DU' in text
        assert 'internal=marginal' in text
        assert 'Внутренние моды: marginal' in text
        assert 'Частотный gate: FAIL.' in text
        assert 'Вал Ø32, сталь 45' in text
        assert 'линеаризации: 77' in text
        assert 'Замороженная локальная' in text
        assert 'не доказывает глобальную' in text


def test_nyquist_has_full_and_critical_point_zoom_views():
    from gui.afc_bode import NYQUIST_ZOOM_X, NYQUIST_ZOOM_Y

    assert NYQUIST_ZOOM_X == (-2.0, 0.0)
    assert NYQUIST_ZOOM_Y == (-1.0, 1.0)
