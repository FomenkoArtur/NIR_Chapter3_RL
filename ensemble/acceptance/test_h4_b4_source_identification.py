import numpy as np
import pytest

import plant_reduced_b4 as B4
from tools import identify_b4_source_ranges as ID


def test_first_order_source_fit_recovers_signed_gain_time_constant_and_delay():
    ticks = np.arange(ID.RESPONSE_WINDOW + 1, dtype=float)
    expected = {"gain": -1.7, "tau": 6.5, "theta": 2.25}
    response = ID._first_order_step(ticks, **expected)
    fit = ID.fit_first_order_step(ticks, response)
    assert fit["status"] == "FIT"
    assert fit["K_signed"] == pytest.approx(expected["gain"], abs=1e-5)
    assert fit["T"] == pytest.approx(expected["tau"], abs=1e-4)
    assert fit["theta"] == pytest.approx(expected["theta"], abs=1e-12)
    assert fit["fit_r2"] == pytest.approx(1.0, abs=1e-10)


def test_two_lag_fit_uses_full_registered_b4_delay_grid():
    ticks = np.arange(ID.RESPONSE_WINDOW + 1, dtype=float)
    expected = {"gain": 1.4, "t1": 2.5, "t2": 9.0, "theta": 15.25}
    response = ID._two_lag_step(ticks, **expected)
    fit = ID.fit_two_lag_step_b4(ticks, response)
    assert fit["status"] == "FIT"
    assert fit["K_signed"] == pytest.approx(expected["gain"], abs=1e-4)
    assert fit["T1"] == pytest.approx(expected["t1"], abs=1e-3)
    assert fit["T2"] == pytest.approx(expected["t2"], abs=1e-3)
    assert fit["theta"] == pytest.approx(expected["theta"], abs=1e-12)


def test_oscillation_signature_distinguishes_underdamped_and_monotonic_responses():
    ticks = np.arange(ID.RESPONSE_WINDOW + 1, dtype=float)
    oscillatory = ID._second_order_step(ticks, 1.2, 0.5, 0.3, 1.0)
    monotonic = ID._first_order_step(ticks, 1.2, 5.0, 1.0)
    assert ID.oscillation_signature(ticks, oscillatory)["qualifies"]
    assert not ID.oscillation_signature(ticks, monotonic)["qualifies"]


def test_damped_fit_recovers_registered_second_order_parameters():
    ticks = np.arange(ID.RESPONSE_WINDOW + 1, dtype=float)
    expected = {"gain": -0.8, "wn": 0.45, "zeta": 0.35, "theta": 1.75}
    response = ID._second_order_step(ticks, **expected)
    fit = ID.fit_damped_step(ticks, response)
    assert fit["status"] == "FIT"
    assert fit["K_signed"] == pytest.approx(expected["gain"], abs=1e-4)
    assert fit["wn"] == pytest.approx(expected["wn"], abs=1e-4)
    assert fit["zeta"] == pytest.approx(expected["zeta"], abs=1e-4)
    assert fit["theta"] == pytest.approx(expected["theta"], abs=1e-12)


def test_unidentifiable_class_d_is_kept_as_explicit_synthetic_prior():
    results = [{"class_fits": {name: [{"channel": channel, "fit": {
        "status": "FIT", "K_abs": 1.0, "theta": 0.0, "T": 3.0,
        "fit_nrmse": 0.1, "delay_at_grid_boundary": True,
        "oscillation_signature": {"qualifies": False}, "source_range_eligible": False,
    }} for channel in channels] for name, channels in ID.CLASS_CHANNELS.items()}}]
    summary = ID._range_summary(results)
    assert summary["D_oscillatory"]["status"] == "SYNTHETIC_EXTENSION"
    assert summary["D_oscillatory"]["design_prior"]["zeta"] == list(B4.DESIGN_RANGES[3]["zeta"])


def test_amendment_hash_constant_matches_the_committed_protocol_file():
    assert ID.sha256_file(ID.PROTOCOL_PATH) == ID.PROTOCOL_SHA256
