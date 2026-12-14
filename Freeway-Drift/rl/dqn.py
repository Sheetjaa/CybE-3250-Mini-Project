"""Standard one-step DQN, including its network, replay and optimizer."""

from collections import deque
from copy import deepcopy
import random
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .environment import ACTIONS


class Transition(NamedTuple):
    observation: tuple
    action: int
    reward: float
    next_observation: tuple
    terminated: bool
    truncated: bool


class DQN:
    def __init__(self, seed, scales, config):
        self.config = config
        self.rng = random.Random(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed % (2**63))
            self.online = nn.Sequential(nn.Linear(len(scales),64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),
                                        nn.Linear(64,len(ACTIONS)))
        self.target = deepcopy(self.online).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(),lr=config['lr'])
        self.memory = deque(maxlen=config['replay_capacity'])
        self.scales = torch.tensor(scales,dtype=torch.float32)
        self.decisions = self.updates = 0
        self.last_loss = None
        self.trace = None

    @property
    def epsilon(self):
        start,end,length = self.config['epsilon']
        return max(end,start-self.decisions/length*(start-end))

    def encode(self, observations):
        return torch.tensor(observations,dtype=torch.float32)/self.scales

    @torch.no_grad()
    def choose(self, observation, training=False):
        q=self.online(self.encode(observation))
        epsilon=self.epsilon if training else 0.
        exploratory=training and self.rng.random()<epsilon
        action=self.rng.randrange(len(ACTIONS)) if exploratory else int(q.argmax())
        return action,dict(q_values=q.tolist(),epsilon=epsilon,exploratory=exploratory)

    def learn(self, transition, trace=False):
        self.memory.append(transition)
        self.decisions+=1
        cfg=self.config
        if len(self.memory)<max(cfg['warmup'],cfg['batch']) or self.decisions%cfg['train_every']:
            return
        sampled=self.rng.sample(self.memory,cfg['batch'])
        observations,actions,rewards,next_obs,terminated,_=zip(*sampled)
        online=self.online(self.encode(observations))
        chosen=online.gather(1,torch.tensor(actions).unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target_q=self.target(self.encode(next_obs))
            future=target_q.max(dim=1).values.masked_fill(torch.tensor(terminated),0.)
            targets=torch.tensor(rewards,dtype=torch.float32)+cfg['gamma']*future
        loss=F.smooth_l1_loss(chosen,targets)
        self.optimizer.zero_grad()
        loss.backward()
        norm=nn.utils.clip_grad_norm_(self.online.parameters(),10.)
        if trace:
            i=int((targets-chosen.detach()).abs().argmax())
            action=actions[i]
            weight=self.online[-1].weight
            column=int(weight.grad[action].abs().argmax())
            self.trace=dict(decisions=self.decisions,sampled=sampled[i]._asdict(),
                online_q=online[i].detach().tolist(),target_next_q=target_q[i].tolist(),
                bellman_target=targets[i].item(),td_error=(targets[i]-chosen[i]).item(),
                smooth_l1=F.smooth_l1_loss(chosen[i],targets[i]).item(),batch_loss=loss.item(),
                gradient_norm=norm.item(),action=action,column=column,weight_before=weight[action,column].item())
        self.optimizer.step()
        if trace:
            self.trace['weight_after']=weight[action,column].item()
        self.updates+=1
        self.last_loss=loss.item()
        if self.updates%cfg['target_every']==0:
            self.target.load_state_dict(self.online.state_dict())

    def load_weights(self, state):
        self.online.load_state_dict(state)
        self.target.load_state_dict(state)

    def recovery_state(self):
        columns=zip(*self.memory)
        dtypes=(torch.float64,torch.int64,torch.float64,torch.float64,torch.bool,torch.bool)
        return dict(target=self.target.state_dict(),optimizer=self.optimizer.state_dict(),
                    replay=[torch.tensor(c,dtype=d) for c,d in zip(columns,dtypes)],
                    agent_rng=self.rng.getstate(),torch_rng=torch.get_rng_state(),last_loss=self.last_loss)

    def restore(self, state):
        self.load_weights(state['online'])
        self.target.load_state_dict(state['target'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.memory.clear()
        if state.get('replay'):
            self.memory.extend(Transition(tuple(o),a,r,tuple(n),end,cut)
                               for o,a,r,n,end,cut in zip(*(c.tolist() for c in state['replay'])))
        self.decisions,self.updates=state['decisions'],state['updates']
        self.rng.setstate(state['agent_rng'])
        torch.set_rng_state(state['torch_rng'])
        self.last_loss=state.get('last_loss')
