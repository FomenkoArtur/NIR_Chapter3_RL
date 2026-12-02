"""Adapter for loading the PPO policy into GUI and numpy simulation."""

import rl_core as R
import rl_trainer
from config_rl import RL


class Controller:
    """Provides both device evaluation and numpy-facing closed-loop interfaces."""

    def __init__(self, ac, feat=None):
        self.ac, self.feat = ac, feat or RL['FEAT']

    def policy(self):
        return R.RLPolicy(self.ac, self.feat)

    def regulator(self):
        return R.RLRegulator(self.ac)


def load_controller(path=None):
    feat, ac = rl_trainer.load(path)
    return Controller(ac, feat)