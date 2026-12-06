import json

import numpy as np
import torch

from h4_curriculum import H4Curriculum
from h4_orchestration import H4RunBudget, H4TrainingOrchestrator
from h4_policy import H4CNN
from h4_rollouts import H4RolloutCollector
from h4_training import H4ThreePhaseTrainer


class ZeroExpert:
    name = "zero-pid-orchestration-fixture"

    def reset(self, batch_size):
        self.batch_size = batch_size

    def act(self, measurement, tick):
        return np.zeros((self.batch_size, 8), dtype=float)


def test_b1_rollout_budget_matches_preregistration():
    budget = H4RunBudget()
    assert budget.on_policy_transitions_per_level == 1_423_360


def test_three_phase_orchestration_saves_atomic_summaries_and_resumes(tmp_path):
    torch.manual_seed(20261206)
    model = H4CNN(window=8, latent_dim=48, hidden=32)
    trainer = H4ThreePhaseTrainer(model, device="cpu", learning_rate=1e-3)
    collector = H4RolloutCollector(lambda _env: ZeroExpert(), window=8)
    budget = H4RunBudget(bc_epochs=1, privileged_ppo_updates=1,
                         dagger_rounds=1, policy_ppo_updates=1,
                         batch_size=2, horizon=8)
    curriculum = H4Curriculum(expansion_step=1.0, required_successes=1)
    validation_seeds = []

    def validate(_model, level, adr_progress, seed):
        validation_seeds.append(seed)
        return {"split": "validation", "level": level, "adr_progress": adr_progress,
                "finite_fraction": 1.0, "median_iae_ratio": 1.0}

    runner = H4TrainingOrchestrator(
        trainer, collector, validate, tmp_path, run_seed=68_000_001, budget=budget,
        source_commit="test-source", curriculum=curriculum,
        require_clean_source=False)
    result = runner.run_level(0)

    assert result["status"] == "level_budget_complete"
    assert result["total_transitions"] == budget.on_policy_transitions_per_level == 42
    assert len(validation_seeds) == 4
    assert len(set(validation_seeds)) == 1
    checkpoint = tmp_path / "level_0" / "latest.pt"
    assert checkpoint.is_file()
    assert len(list(tmp_path.glob("validation_L0_*.json"))) == 4
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    dagger_path = saved["metadata"]["dagger_buffer_path"]
    assert dagger_path
    assert saved["metadata"]["dagger_buffer_sha256"]
    dagger_buffer = torch.load(dagger_path, map_location="cpu", weights_only=True)
    assert dagger_buffer["history"].shape == (14, 16, 8)
    summary_path = tmp_path / "level_0_summary.json"
    assert json.loads(summary_path.read_text(encoding="utf-8"))["status"] == "level_budget_complete"

    resumed_trainer = H4ThreePhaseTrainer(
        H4CNN(window=8, latent_dim=48, hidden=32), device="cpu", learning_rate=1e-3)
    resumed = H4TrainingOrchestrator(
        resumed_trainer, collector, validate, tmp_path, run_seed=68_000_001, budget=budget,
        source_commit="test-source", curriculum=H4Curriculum(
            expansion_step=1.0, required_successes=1),
        require_clean_source=False)
    cursor = resumed.resume(checkpoint)
    assert cursor["phase"] == "policy_ppo"
    assert cursor["next_update"] == 1
    assert resumed_trainer.phase == "policy"
    assert resumed.dagger_buffer["history"].shape == (14, 16, 8)
    assert resumed.run_level(0, resume=True)["records"] == 0
    assert resumed.advance_level() == 1
    assert json.loads(summary_path.read_text(encoding="utf-8"))["status"] == "level_budget_complete"
    assert (tmp_path / "level_0_curriculum_transition.json").is_file()
