"""Offline checkpoint inspection only. No gameplay policy or trainer."""
from torch import nn

from . import load_weights
from .environment import ACTIONS, FEATURE_NAMES


def load_dqn():
    data = load_weights('dqn/renewable.pt',
                        'ec78789364331071999e10bcf212966268353e0a2214b4e8d11d6ad7a1aae87f')
    network = nn.Sequential(nn.Linear(len(FEATURE_NAMES), 64), nn.ReLU(),
                            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, len(ACTIONS)))
    network.load_state_dict(data['online'])
    return network.eval().requires_grad_(False)
