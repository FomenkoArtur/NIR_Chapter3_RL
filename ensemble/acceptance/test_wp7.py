import pytest

def test_soft_deadzone():
    """Проверяет, что мягкая мёртвая зона обнуляет малые сигналы."""
    torch = pytest.importorskip('torch')
    from rl_core import soft_deadzone

    thr = 0.1
    # малые сигналы (в том числе ровно на пороге) -> строго ноль
    small = torch.tensor([0.0, 0.05, -0.05, 0.1, -0.1, 0.099])
    out_small = soft_deadzone(small, thr)
    assert torch.all(out_small == 0), "Сигналы |u| <= порога должны обнуляться"

    # большие сигналы не обнуляются и сдвинуты к нулю на порог
    big = torch.tensor([0.5, -0.5, 1.0])
    out_big = soft_deadzone(big, thr)
    assert torch.all(out_big != 0), "Сигналы |u| > порога не должны обнуляться"
    assert torch.allclose(out_big, torch.sign(big) * (big.abs() - thr)), \
        "Сигнал выше порога должен быть сдвинут к нулю на величину порога"

def test_improved_reward():
    """Ложные действия и ошибки каждого канала имеют отдельные веса награды."""
    from config_rl import RL
    reward = RL['REWARD_CH']
    assert reward['FA'] > 0 and reward['FA_THR'] < 0.1
    assert reward['A'] > 0 and reward['B'] > 0 and reward['OUT'] > 0


def test_training_iterations():
    """Проверяет число PPO итераций в новой конфигурации."""
    from config_rl import RL
    assert RL['PPO']['ITERS'] == 200


def test_actor_has_no_cross_channel_coupling():
    """Channel-wise actor does not couple one channel's input into other outputs."""
    torch = pytest.importorskip('torch')
    import config
    from config_rl import RL_ARCH
    from rl_core import ActorCritic

    ac = ActorCritic(dict(RL_ARCH)).eval()
    baseline = torch.zeros((1, config.N_PARAMS, config.WINDOW))
    extra = torch.zeros((1, 0))
    u_prev = torch.zeros((1, config.N_PARAMS))
    expected = ac.actor(baseline, extra, u_prev)
    changed = baseline.clone()
    changed[:, 5, :] = torch.linspace(-1.0, 1.0, config.WINDOW)
    actual = ac.actor(changed, extra, u_prev)

    unaffected = [i for i in range(config.N_PARAMS) if i != 5]
    assert torch.allclose(actual[:, unaffected], expected[:, unaffected], atol=0.0, rtol=0.0)
