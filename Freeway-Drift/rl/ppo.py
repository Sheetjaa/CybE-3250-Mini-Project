"""Deterministic inference for the recovery actor."""
import torch
from torch import nn

from . import load_weights
from .environment import ACTIONS, SCALES, encode_observation, geometry


class RecoveryActor:
    def __init__(self):
        data = load_weights('ppo/recovery.pt',
                            '2b88fc9d8606dec1dc2ffebd6f0b1f6b6c6f3939cd733cd659bf40c5051a6d11')
        self.repeat = data['config']['task']['action_repeat']
        self.scales = torch.tensor(SCALES, dtype=torch.float32)
        self.actor = nn.Sequential(nn.Linear(len(SCALES), 64), nn.Tanh(),
                                   nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, len(ACTIONS)))
        self.actor.load_state_dict(data['actor'])
        self.actor.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, observation):
        _, origin, roads, danger = geometry(observation['settings']['seed'])
        vehicles = ((o['id'], o['x'], o['y'], o['a'], o['vx'], o['vy'])
                    for o in observation['world']['objects']
                    if o['type'] == 'traffic' and o.get('active'))
        features = encode_observation(observation['car'], origin, roads, danger, vehicles)
        inputs = torch.as_tensor(features, dtype=torch.float32) / self.scales
        logits = self.actor(inputs)
        self.probabilities = logits.log_softmax(dim=-1).exp().tolist()
        return ACTIONS[logits.argmax().item()]
