import pytest

def test_reward_config():
    from config_rl import RL
    reward = RL['REWARD_CH']
    assert reward['A'] > 0 and reward['B'] > 0 and reward['OUT'] > 0
    assert reward['FA'] > 0 and reward['FA_BAND'] > 0

def test_reward_logic():
    import inspect
    pytest.importorskip('torch')
    from rl_env import RLEnv
    src = inspect.getsource(RLEnv._reward_channel)
    assert 'FA_BAND' in src, "В _reward нет логики FA_BAND"
    assert "'FA'" in src, "В награде нет штрафа за ложные действия"
    assert "'OUT'" in src and "'BONUS'" in src
