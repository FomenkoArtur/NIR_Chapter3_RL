import numpy as np
import pytest
import torch

from tools.diagnose_h4_b3_overfit import (
    _regression_metrics,
    _ridge_predict,
    run_diagnostic,
)
from tools.run_h4_b3_overfit_attempt2 import (
    AMENDMENT,
    ATTEMPT1_EVALUATION_SEEDS,
    EVALUATION_SENSOR_SEEDS,
    INITIALIZATION_SEED,
    TRAIN_SENSOR_SEEDS,
    VALIDATION_SENSOR_SEEDS,
    _verify_source_manifest,
    applied_increment_targets,
)


def test_regression_metrics_reports_perfect_fit():
    target = np.asarray([[1.0, -1.0], [2.0, 0.0], [3.0, 1.0]])

    metrics = _regression_metrics(target, target.copy())

    assert metrics["r2_global"] == pytest.approx(1.0)
    assert metrics["r2_per_output"] == pytest.approx([1.0, 1.0])
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(0.0)


def test_ridge_recovers_a_linear_multioutput_rule():
    rng = np.random.default_rng(42)
    train_x = rng.normal(size=(80, 5))
    test_x = rng.normal(size=(30, 5))
    coefficients = rng.normal(size=(5, 3))
    bias = np.asarray([0.3, -0.5, 1.0])
    train_y = train_x @ coefficients + bias
    test_y = test_x @ coefficients + bias

    prediction = _ridge_predict(train_x, train_y, test_x, alpha=1e-10)

    assert _regression_metrics(test_y, prediction)["r2_global"] > 0.999999


def test_diagnostic_refuses_to_overwrite_an_existing_report(tmp_path):
    output = tmp_path / "existing.json"
    output.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        run_diagnostic("missing-sanity.json", "missing-identification.json",
                       "missing-qualification.json", output)

    assert output.read_text(encoding="utf-8") == "keep"


def test_applied_increment_targets_match_environment_magnitude_and_slew_clips():
    history = torch.zeros((3, 16, 2), dtype=torch.float32)
    history[1, 8:, -1] = 0.9
    history[2, 8:, -1] = -0.9
    batch = {
        "history": history,
        "expert_raw": torch.tensor([[4.0] * 8, [4.0] * 8, [-4.0] * 8]),
    }

    target = applied_increment_targets(batch, du_max=0.25, action_slew=0.25)

    assert torch.allclose(target[0], torch.ones(8))
    assert torch.allclose(target[1], torch.full((8,), 0.4))
    assert torch.allclose(target[2], torch.full((8,), -0.4))
    assert bool((target.abs() <= 1.0).all())


def test_attempt2_seed_blocks_are_disjoint_from_attempt1_evaluation():
    blocks = (set(TRAIN_SENSOR_SEEDS), set(VALIDATION_SENSOR_SEEDS),
              set(EVALUATION_SENSOR_SEEDS), set(ATTEMPT1_EVALUATION_SEEDS),
              {INITIALIZATION_SEED})

    assert not any(left.intersection(right)
                   for index, left in enumerate(blocks)
                   for right in blocks[index + 1:])
    assert all(66_000_000 <= seed < 67_000_000
               for block in blocks for seed in block)


def test_published_a4_manifest_matches_all_frozen_source_hashes():
    text = AMENDMENT.read_text(encoding="utf-8")

    registered = _verify_source_manifest(text)

    assert "tools/run_h4_b3_overfit_attempt2.py" in registered
    assert "docs/PREREGISTRATION_B3_AMENDMENT_3_SANITY.md" in registered