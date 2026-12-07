import numpy as np
import pytest
import torch

from h4_policy import H4CNN
from h4_rollouts import H4RolloutCollector, H4RolloutEnvironment, _raw_expert_target


class ZeroExpert:
    name = "zero-pid-fixture"

    def reset(self, batch_size):
        self.batch_size = batch_size

    def act(self, measurement, tick):
        assert measurement.shape == (self.batch_size, 8)
        return np.zeros((self.batch_size, 8), dtype=float)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_h4_rollout_env_is_deterministic_and_blocks_final_splits(level):
    first = H4RolloutEnvironment(level, batch_size=4, seed=20261206, adr_progress=0.25, horizon=12)
    second = H4RolloutEnvironment(level, batch_size=4, seed=20261206, adr_progress=0.25, horizon=12)

    assert first.scenario_names == second.scenario_names
    assert first.seeds == second.seeds
    assert len(set(first.seeds.values())) == 3
    assert first.profile_hashes == second.profile_hashes
    assert np.array_equal(first.measurement, second.measurement)
    with pytest.raises(ValueError, match="final/control"):
        H4RolloutEnvironment(level, batch_size=1, seed=1, split="final")


def test_fopdt_training_excitation_uses_reproducible_setpoint_steps():
    first = H4RolloutEnvironment(0, batch_size=3, seed=20261208, horizon=40,
                                 split="train", scenario_names=["S1", "S2", "S3"],
                                 setpoint_excitation=True)
    second = H4RolloutEnvironment(0, batch_size=3, seed=20261208, horizon=40,
                                  split="train", scenario_names=["S1", "S2", "S3"],
                                  setpoint_excitation=True)
    assert np.array_equal(first.setpoint, second.setpoint)
    assert np.all(first.onset == 12)
    assert np.allclose(np.max(np.abs(first.setpoint), axis=1), 0.12)
    assert not np.array_equal(first.profile_hashes, H4RolloutEnvironment(
        0, batch_size=3, seed=20261208, horizon=40, split="train",
        scenario_names=["S1", "S2", "S3"],
        setpoint_excitation=False).profile_hashes)
    quiet = H4RolloutEnvironment(0, batch_size=1, seed=20261208, horizon=40,
                                 split="validation", scenario_names=["S4"],
                                 setpoint_excitation=True)
    assert not np.any(quiet.setpoint)
    assert quiet.onset[0] == 39


@pytest.mark.parametrize("level", [0, 1, 2])
def test_h4_actuator_command_history_respects_absolute_and_slew_limits(level):
    env = H4RolloutEnvironment(level, batch_size=2, seed=97, adr_progress=1.0, horizon=10)
    previous = env.previous_applied.copy()

    for _ in range(5):
        _, _, applied_command = env.step(np.ones((2, 8), dtype=float))
        assert np.all(np.abs(applied_command) <= 1.0)
        assert np.all(np.abs(applied_command - previous) <= 0.25 + 1e-12)
        previous = applied_command


@pytest.mark.parametrize("level", [0, 1, 2])
@pytest.mark.parametrize("phase", ["privileged", "adaptation", "policy"])
def test_h4_collector_outputs_finite_training_batch_without_hidden_actor_inputs(level, phase):
    model = H4CNN(window=8, latent_dim=48, hidden=32)
    collector = H4RolloutCollector(lambda _env: ZeroExpert(), window=8)

    batch, telemetry = collector.collect(
        model, level=level, batch_size=4, seed=20261207, adr_progress=0.2,
        phase=phase, device="cpu", split="train", horizon=12)

    assert batch["history"].shape == (44, 16, 8)
    assert batch["privileged_z"].shape == (44, 48)
    assert batch["expert_raw"].shape == (44, 8)
    assert batch["rollout_raw"].shape == (44, 8)
    assert batch["old_log_prob"].shape == (44,)
    assert batch["advantages"].shape == (44,)
    assert batch["returns"].shape == (44,)
    assert all(torch.isfinite(value).all() for value in batch.values())
    assert telemetry["level"] == level
    assert telemetry["episodes"] == 4
    assert telemetry["decisions"] == 44
    assert telemetry["split"] == "train"
    assert telemetry["setpoint_excitation"] is (level in (0, 1))
    assert telemetry["divergences"] == 0


def test_h4_expert_demonstrations_reuse_safe_zero_action_target():
    model = H4CNN(window=8, latent_dim=48, hidden=32)
    collector = H4RolloutCollector(lambda _env: ZeroExpert(), window=8)

    batch, telemetry = collector.collect(
        model, level=0, batch_size=2, seed=120, phase="privileged",
        device="cpu", horizon=8, behavior="expert")

    assert batch["history"].shape == (14, 16, 8)
    assert torch.count_nonzero(batch["expert_raw"]) == 0
    assert torch.count_nonzero(batch["rollout_raw"]) == 0
    assert telemetry["behavior"] == "expert"


def test_expert_delta_encoding_round_trips_through_policy_command():
    model = H4CNN(window=8, latent_dim=48, hidden=32, du_max=0.25)
    previous = torch.tensor([[0.10, -0.20, 0.0, 0.4, -0.5, 0.1, 0.0, -0.1]])
    desired = np.array([[0.15, -0.10, 0.05, 0.25, -0.25, 0.0, 0.10, -0.2]])

    target = _raw_expert_target(desired, previous.numpy(), model.du_max)
    applied = model.command(torch.as_tensor(target, dtype=torch.float32), previous)

    assert np.allclose(target, (desired - previous.numpy()) / model.du_max)
    assert np.allclose(applied.numpy(), desired, atol=1e-7, rtol=0.0)


def test_privileged_policy_context_retains_temporal_measurement_features():
    model = H4CNN(window=8, latent_dim=48, hidden=32).eval()
    with torch.no_grad():
        model.actor[-1].weight.normal_(mean=0.0, std=0.1)
    first = torch.zeros((1, 16, 8))
    second = first.clone()
    first[:, 0, -2] = 0.25
    second[:, 0, -2] = -0.25
    first[:, :8, -1] = second[:, :8, -1] = 0.1
    first[:, 8:, -1] = second[:, 8:, -1] = 0.05
    privileged = torch.zeros((1, 48))

    first_output = model(first, privileged)["mean"]
    second_output = model(second, privileged)["mean"]

    assert not torch.allclose(first_output, second_output)
