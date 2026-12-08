import numpy as np
import pytest
import torch

import plant_equations as O
import plant_fopdt as F
from h4_experts import (FOPDTSIMCExpert, FixedFOPDTPIExpert, RegisteredODEMPCExpert, RegisteredODEPIDExpert,
                        build_expert_registry,
                        expert_factory, load_expert_registry, save_expert_registry,
                        simc_pi_gains, validate_expert_registry)
from h4_rollouts import H4RolloutEnvironment
from h4_sanity import evaluate
from h4_policy import H4CNN
from h4_training import H4ThreePhaseTrainer
from h4_sanity import (_overfit_pipeline_failed, _sanity_setpoint_excitation,
                       run_level_sanity)
from tools.run_h4_sanity import _stop_sanity_ladder


def test_expert_registry_is_hashed_and_covers_pid_and_exact_model_mpc(tmp_path):
    registry = build_expert_registry()

    assert validate_expert_registry(registry)
    assert registry["selection"]["holdout_access"] is False
    assert set(registry["level_2"]["products"]) == set(O.PRODUCTS)
    for entry in registry["level_2"]["products"].values():
        assert len(entry["pid"]["kp"]) == 8
        assert entry["mpc"]["exact_product_model"] is True

    path = save_expert_registry(registry, tmp_path / "experts.json")
    loaded = load_expert_registry(path, registry["registry_sha256"])
    assert loaded["registry_sha256"] == registry["registry_sha256"]
    loaded["selection"]["level_0"] = "tampered"
    with pytest.raises(ValueError, match="SHA-256"):
        validate_expert_registry(loaded)


@pytest.mark.parametrize("level", (0, 1))
def test_simc_expert_returns_finite_bounded_slew_limited_commands(level):
    params = F.sample_params(np.random.default_rng(42), 3, level=level,
                             split="train", adr_progress=0.25)
    kp, ki = simc_pi_gains(params)
    expert = FOPDTSIMCExpert(params, level)
    expert.reset(3)
    first = expert.act(np.full((3, 8), 0.3))
    second = expert.act(np.full((3, 8), 0.3))

    assert np.isfinite(kp).all() and np.isfinite(ki).all()
    assert first.shape == second.shape == (3, 8)
    assert np.all(np.abs(first) <= 1.0)
    assert np.all(np.abs(second - first) <= 0.25 + 1e-12)


@pytest.mark.parametrize("level", (0, 1))
def test_fixed_base_pi_uses_one_gain_vector_without_decoupling(level):
    params = F.sample_params(np.random.default_rng(814), 4, level=level,
                             split="family_qualification")
    fixed = FixedFOPDTPIExpert(params, level)
    fixed.reset(4)
    command = fixed.act(np.full((4, 8), 0.2))

    assert fixed.decouple is False
    assert np.all(fixed.kp == fixed.kp[0])
    assert np.all(fixed.ki == fixed.ki[0])
    assert np.isfinite(command).all()
    assert np.max(np.abs(command)) <= 0.25 + 1e-12


def test_level2_registered_pid_factory_matches_products_and_limits_actions():
    registry = build_expert_registry()
    env = H4RolloutEnvironment(2, 4, 101, horizon=12, split="train",
                               scenario_names=["S1", "S2", "S3", "S4"])
    expert = expert_factory(registry)(env)
    assert isinstance(expert, RegisteredODEPIDExpert)
    expert.reset(4)
    action = expert.act(np.full((4, 8), 0.5), 0)

    assert action.shape == (4, 8)
    assert np.isfinite(action).all()
    assert np.all(np.abs(action) <= 0.25 + 1e-12)


def test_level2_registered_exact_model_mpc_runs_from_measurements():
    registry = build_expert_registry()
    env = H4RolloutEnvironment(2, 1, 202, horizon=3, split="train",
                               scenario_names=["S4"])
    expert = expert_factory(registry, level2_controller="mpc")(env)
    assert isinstance(expert, RegisteredODEMPCExpert)
    expert.reset(1)
    action = expert.act(np.zeros((1, 8)), 0)

    assert action.shape == (1, 8)
    assert np.isfinite(action).all()
    assert np.all(np.abs(action) <= 1.0)


def test_privileged_imitation_update_trains_expert_and_signature_heads():
    torch.manual_seed(321)
    model = H4CNN(window=8, latent_dim=48, hidden=32)
    batch = {
        "history": torch.randn((4, 16, 8)),
        "privileged_z": torch.randn((4, 48)),
        "expert_raw": torch.randn((4, 8)) * 0.1,
        "rollout_raw": torch.zeros((4, 8)),
        "old_log_prob": torch.zeros(4),
        "advantages": torch.zeros(4),
        "returns": torch.zeros(4),
    }
    trainer = H4ThreePhaseTrainer(model, learning_rate=1e-3)

    metrics = trainer.privileged_imitation_update(batch)

    assert trainer.phase == "privileged"
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["imitation"] >= 0.0
    assert metrics["latent"] >= 0.0


def test_sanity_evaluator_is_repeatable_and_refuses_holdout():
    registry = build_expert_registry()
    kwargs = dict(level=0, registry=registry, seed=201, batch_size=1,
                  scenario_names=["S1"], profile_seed=301,
                  disturbance_seed=302, sensor_seed=303, horizon=55,
                  controller="expert")
    first = evaluate(**kwargs)
    second = evaluate(**kwargs)

    assert first == second
    assert first[0]["profile_id"]
    assert first[0]["scenario"] == "S1"
    assert np.isfinite(first[0]["IAE"])
    with pytest.raises(ValueError, match="control/final"):
        evaluate(**{**kwargs, "split": "final"})


@pytest.mark.parametrize("status", ("STOP_FAMILY_FAILED", "STOP_FAMILY_UNDEFINED", "STOP_DAGGER_FAILED"))
def test_any_unpassed_or_undefined_gate_stops_higher_level_sanity(status):
    assert _stop_sanity_ladder({"status": status})


def test_overfit_pipeline_failure_stops_higher_level_sanity():
    assert _stop_sanity_ladder({"status": "STOP_OVERFIT_FAIL"})


def test_higher_level_sanity_refuses_to_start_without_a_qualified_family():
    registry = build_expert_registry()
    result = run_level_sanity(0, registry, seed=992, qualification=None)

    assert result["status"] == "STOP_FAMILY_UNQUALIFIED"
    assert result["overfit_one_profile"]["status"] == "NOT_RUN"
    assert result["family_5_to_10_profiles"]["status"] == "NOT_RUN"
    assert result["dagger_vs_privileged"]["status"] == "NOT_RUN"


def test_sanity_ladder_checks_each_individual_gate_even_if_top_status_says_pass():
    result = {
        "status": "PASS",
        "overfit_one_profile": {"status": "PASS"},
        "family_5_to_10_profiles": {"status": "UNDEFINED"},
        "dagger_vs_privileged": {"status": "PASS"},
    }
    assert _stop_sanity_ladder(result)


def test_undefined_overfit_stops_sanity_ladder_before_family_gate():
    assert _overfit_pipeline_failed({"status": "UNDEFINED"})
    assert not _overfit_pipeline_failed({"status": "PASS"})
    assert _overfit_pipeline_failed({"status": "FAIL"})


def test_sanity_train_and_validation_use_registered_setpoint_excitation_levels():
    assert _sanity_setpoint_excitation(0)
    assert _sanity_setpoint_excitation(1)
    assert not _sanity_setpoint_excitation(2)