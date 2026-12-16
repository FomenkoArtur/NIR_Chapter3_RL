import numpy as np
import pytest
import torch

import c1_h6_protocol as H6
import c1_h9_protocol as H9
import plant_c1 as Plant
from c1_h9_policy import C1H9CNN
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS


def test_h9_fresh_seed_blocks_are_disjoint_and_holdouts_stay_sealed():
    assert H9.validate_seed_blocks()
    assert H9.RUN_SEEDS == (194_000_000, 194_000_003)
    assert H9.BC_DEMO_SEEDS == (193_000_000, 193_000_159)
    assert H9.DAGGER_ROLLOUT_SEEDS == (193_001_000, 193_001_479)
    assert H9.EVALUATION_SEEDS == (193_002_000, 193_002_159)
    assert H9.BALANCED_SAMPLER_SEEDS == (193_003_000, 193_003_001, 193_003_002)
    assert H9.BOOTSTRAP_SEEDS == (193_004_000, 193_013_999)
    assert H6.SEED_BLOCKS["c1_independent_test_profiles_sealed"] == [154_000_000, 154_000_299]


def test_h9_policy_action_is_class_conditioned_but_accepts_only_history():
    model = C1H9CNN()
    sample = torch.zeros((2, INPUT_CHANNELS, HISTORY))
    action, parameter_prediction, class_logits = model.forward_all(sample)
    assert torch.count_nonzero(action) == 0
    assert parameter_prediction.shape == (2, Plant.N_X, AUX_PARAMETER_DIM)
    assert class_logits.shape == (2, Plant.N_X, 4)
    assert model.action_head.in_features == 16 + Plant.N_X * 4
    with torch.no_grad():
        model.action_head.weight.normal_(0.0, 0.1)
    model.zero_grad(set_to_none=True)
    model(sample).square().mean().backward()
    assert model.class_head.weight.grad is not None
    assert torch.isfinite(model.class_head.weight.grad).all()


def test_h9_scenario_id_is_not_a_policy_argument():
    model = C1H9CNN()
    with pytest.raises(TypeError):
        model(torch.zeros((1, INPUT_CHANNELS, HISTORY)), scenario_id=torch.tensor([3]))