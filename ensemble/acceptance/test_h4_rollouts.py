import numpy as np
import pytest
import torch

from h4_policy import H4CNN
from h4_rollouts import H4RolloutCollector, H4RolloutEnvironment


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
