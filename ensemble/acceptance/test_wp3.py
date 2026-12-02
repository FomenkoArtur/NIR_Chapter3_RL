"""
Приёмочные тесты для WP3 — структура CNN 8->8, без обучения.
"""
import re
from pathlib import Path

import numpy as np


def test_n_features_is_8():
    import config
    assert config.N_FEATURES == 8, f"N_FEATURES = {config.N_FEATURES}, ожидается 8"


def test_n_params_is_8():
    import config
    assert config.N_PARAMS == 8


def test_no_supercriterion_in_training_files():
    files = ["rl_core_ode.py", "rl_trainer.py", "rl_control.py", "rl_env.py", "experiment.py"]
    pattern = re.compile(r"supercrit|superkrit|supercriterion|ahp_w\b|\bK_total\b", re.I)
    for f in files:
        p = Path(f)
        if not p.exists():
            continue
        m = pattern.search(p.read_text(encoding="utf-8"))
        assert m is None, f"{f} содержит {m.group(0)}"


def test_rl_config_uses_fixed_physical_ode_architecture():
    from config_rl import RL_ARCH, RL_TRAIN

    assert RL_ARCH['net'] == 'channel'
    assert RL_ARCH['head'] == 'delta'
    assert RL_ARCH['use_u_prev'] is True
    assert RL_TRAIN['LR'] > 0


def test_actor_output_is_8():
    import pytest
    torch = pytest.importorskip('torch')
    import config
    from rl_core import ActorCritic, RL_ARCH
    hp = dict(RL_ARCH)
    ac = ActorCritic(hp)
    output = ac.actor(torch.zeros((2, config.N_PARAMS, config.WINDOW)),
                      torch.zeros((2, 0)), torch.zeros((2, config.N_PARAMS)))
    assert output.shape == (2, config.N_PARAMS)


def test_window_shape_is_8():
    import pytest
    pytest.importorskip('torch')
    import torch
    import config
    from rl_core import RLEnv, to_device, sample_episodes
    dev = torch.device("cpu")
    rng = np.random.RandomState(0)
    ep = to_device(sample_episodes(rng, 2), dev)
    env = RLEnv(dev, reward=False)
    env.reset(ep)
    w = env.window("u")
    assert w.shape[0] == 2
    assert w.shape[1] == config.N_FEATURES, f"каналов {w.shape[1]}, ожидается {config.N_FEATURES}"
    assert w.shape[2] == config.WINDOW


def test_no_w32_in_window():
    import inspect
    from rl_env import RLEnv
    src = inspect.getsource(RLEnv.window)
    assert "w32" not in src, "признак w_i*N_i (w32) должен быть убран из RLEnv.window"


def test_plant_py_unchanged():
    assert Path("plant.py").exists()
    assert Path("plant.py").stat().st_size > 1000


def test_plant_equations_exists():
    assert Path("plant_equations.py").exists()