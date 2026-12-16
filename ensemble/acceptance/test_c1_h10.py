import torch

import c1_h8_protocol as H8
import c1_h10_policy as H10Policy
import c1_h10_protocol as H10
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS, N_CLASSES


def test_h10_seed_blocks_are_disjoint_from_all_previous_c1_blocks():
    assert H10.validate_seed_blocks()
    assert H10.RUN_SEEDS == (196_000_000, 196_000_003)
    assert H10.BC_DEMO_SEEDS == (195_000_000, 195_000_159)
    assert H10.DAGGER_ROLLOUT_SEEDS == (195_001_000, 195_001_479)
    assert H10.EVALUATION_SEEDS == (195_002_000, 195_002_159)
    assert H10.BALANCED_SAMPLER_SEEDS == (195_003_000, 195_003_001, 195_003_002)
    assert H10.BOOTSTRAP_SEEDS == (195_004_000, 195_013_999)
    assert H8.SEED_BLOCKS["h8_run_optimizer_seeds"] == [192_000_000, 192_000_003]


def test_h10_action_head_starts_zero_and_depends_on_predicted_class_and_parameters():
    model = H10Policy.C1H10CNN()
    history = torch.zeros((2, INPUT_CHANNELS, HISTORY))
    action, parameter_prediction, class_logits = model.forward_all(history)
    assert torch.count_nonzero(action) == 0
    assert parameter_prediction.shape == (2, Plant.N_X, AUX_PARAMETER_DIM)
    assert class_logits.shape == (2, Plant.N_X, N_CLASSES)
    assert model.action_head.in_features == 16 + Plant.N_X * (N_CLASSES + AUX_PARAMETER_DIM)
    with torch.no_grad():
        model.action_head.weight.normal_(0.0, 0.1)
    model.zero_grad(set_to_none=True)
    model(history).square().mean().backward()
    assert model.class_head.weight.grad is not None
    assert model.parameter_head.weight.grad is not None
    assert torch.isfinite(model.class_head.weight.grad).all()
    assert torch.isfinite(model.parameter_head.weight.grad).all()


def test_h10_actor_does_not_accept_privileged_labels():
    model = H10Policy.C1H10CNN()
    history = torch.zeros((1, INPUT_CHANNELS, HISTORY))
    try:
        model(history, class_target=torch.zeros((1, Plant.N_X), dtype=torch.long))
    except TypeError:
        return
    raise AssertionError("the deployment actor must not accept true class labels")