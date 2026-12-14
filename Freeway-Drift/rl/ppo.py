"""Discrete, on-policy PPO for the shared driving environment."""

from statistics import mean

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .environment import ACTIONS


def advantages(rewards, values, next_values, terminal, truncated, gamma, lam):
    """Bootstrap at time limits, but never propagate GAE through an episode reset."""
    deltas = rewards + gamma * next_values * (~terminal) - values
    result = torch.empty_like(deltas)
    carry = 0.
    for i in range(len(result) - 1, -1, -1):
        carry = deltas[i] + gamma * lam * carry * (~(terminal[i] | truncated[i]))
        result[i] = carry
    return result


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


class PPO:
    def __init__(self, seed, scales, config):
        self.cfg = config
        self.scales = torch.tensor(scales, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor = network(len(scales), len(ACTIONS))
            self.critic = network(len(scales), 1)
            for model, gain in ((self.actor, .01), (self.critic, 1.)):
                for layer in model:
                    if isinstance(layer, nn.Linear):
                        nn.init.orthogonal_(layer.weight, gain if layer is model[-1] else 2**.5)
                        nn.init.zeros_(layer.bias)
        self.parameters = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(self.parameters, lr=config['lr'], eps=1e-5)
        self.rng = torch.Generator().manual_seed(seed)
        self.buffer = []
        self.decisions = self.updates = 0
        self.metrics = {}
        self.trace = None

    @torch.no_grad()
    def choose(self, observation, *, stochastic=False, rng=None):
        x = torch.as_tensor(observation, dtype=torch.float32) / self.scales
        logits = self.actor(x)
        log_prob = logits.log_softmax(dim=-1)
        probs = log_prob.exp()
        action = (torch.multinomial(probs, 1, generator=rng if rng is not None else self.rng)
                  if stochastic else logits.argmax()).item()
        return action, dict(logits=logits.tolist(), probabilities=probs.tolist(),
                            log_probability=log_prob[action].item(), critic_value=self.critic(x).item(),
                            inference='sampled' if stochastic else 'argmax')

    def collect(self, row, following):
        self.buffer.append((row, tuple(following)))
        self.decisions += 1

    def optimize(self, *, trace=False):
        """Consume this rollout once. Returns are fixed throughout the optimizer epochs."""
        if not self.buffer:
            return
        cfg = self.cfg
        rows, next_obs = zip(*self.buffer)
        obs = torch.tensor([r['observation'] for r in rows], dtype=torch.float32) / self.scales
        actions = torch.tensor([r['action'] for r in rows])
        old_logp = torch.tensor([r['log_probability'] for r in rows])
        values = torch.tensor([r['critic_value'] for r in rows])
        rewards = torch.tensor([r['reward'] for r in rows])
        terminal = torch.tensor([r['terminated'] for r in rows])
        truncated = torch.tensor([r['truncated'] for r in rows])
        with torch.no_grad():
            next_values = self.critic(torch.tensor(next_obs, dtype=torch.float32) / self.scales).squeeze(-1)
            raw = advantages(rewards, values, next_values, terminal, truncated, cfg['gamma'], cfg['gae_lambda'])
            returns = raw + values
            adv = (raw - raw.mean()) / (raw.std(unbiased=False) + 1e-8) if cfg['normalize_advantage'] else raw
        batches = []
        for epoch in range(cfg['epochs']):
            order = torch.randperm(len(rows), generator=self.rng)
            for start in range(0, len(rows), cfg['minibatch']):
                ids = order[start:start + cfg['minibatch']]
                dist = Categorical(logits=self.actor(obs[ids]))
                predicted = self.critic(obs[ids]).squeeze(-1)
                difference = dist.log_prob(actions[ids]) - old_logp[ids]
                ratio = difference.exp()
                clip = cfg['clip']
                direct = ratio * adv[ids]
                clipped = ratio.clamp(1 - clip, 1 + clip) * adv[ids]
                policy = -torch.minimum(direct, clipped).mean()
                value = F.mse_loss(predicted, returns[ids])
                entropy = dist.entropy().mean()
                loss = policy + cfg['value_coef'] * value - cfg['entropy_coef'] * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad = nn.utils.clip_grad_norm_(self.parameters, cfg['max_grad_norm'])
                capture = trace and epoch == min(1,cfg['epochs']-1) and start == 0
                if capture:
                    params = (self.actor[-1].weight, self.critic[-1].weight)
                    sample = ids[0].item()
                    weights = [p[0, :6].detach().tolist() for p in params]
                    gradients = [p.grad[0, :6].detach().tolist() for p in params]
                self.optimizer.step()
                self.updates += 1
                with torch.no_grad():
                    kl = (ratio - 1 - difference).mean()
                    fraction = ((ratio - 1).abs() > clip).float().mean()
                    batches.append(dict(policy_loss=policy.item(), value_loss=value.item(),
                                        entropy=entropy.item(), approx_kl=kl.item(), clip_fraction=fraction.item(),
                                        gradient_norm=grad.item(), loss=loss.item()))
                    if capture:
                        row = rows[sample]
                        end = sample + 1
                        while end < len(rows) and not (terminal[end-1] or truncated[end-1]):
                            end += 1
                        self.trace = dict(decisions=self.decisions, optimizer_update=self.updates,
                            rollout_index=sample, minibatch_indices=ids.tolist(), transition=row,
                            next_observation=list(next_obs[sample]), next_value=next_values[sample].item(),
                            td_residual=(rewards[sample]+cfg['gamma']*next_values[sample]*(~terminal[sample])-values[sample]).item(),
                            gae=raw[sample].item(), normalized_advantage=adv[sample].item(),
                            gae_rewards=rewards[sample:end].tolist(), gae_values=values[sample:end].tolist(),
                            gae_next_values=next_values[sample:end].tolist(), gae_terminals=terminal[sample:end].tolist(),
                            gae_truncations=truncated[sample:end].tolist(), value_target=returns[sample].item(),
                            minibatch_critic_before=predicted[0].item(),
                            minibatch_critic_after=self.critic(obs[sample]).item(),
                            rollout_log_probability=old_logp[sample].item(),
                            minibatch_log_probability_before=(old_logp[sample]+difference[0]).item(),ratio=ratio[0].item(),
                            unclipped=direct[0].item(), clipped=clipped[0].item(),
                            minibatch=batches[-1], actor_critic_weights_before=weights, clipped_gradients=gradients,
                            actor_critic_weights_after=[p[0,:6].tolist() for p in params],
                            selected_probability_after=self.actor(obs[sample]).softmax(-1)[actions[sample]].item())
        self.metrics = {key: mean(b[key] for b in batches) for key in batches[0]}
        self.metrics.update(advantage_mean=raw.mean().item(),advantage_std=raw.std(unbiased=False).item(),
                            advantage_min=raw.min().item(),advantage_max=raw.max().item(),rollout_size=len(rows))
        with torch.no_grad():
            target_variance=returns.var(unbiased=False).item()
            residual=(returns-self.critic(obs).squeeze(-1)).var(unbiased=False).item()
            self.metrics['explained_variance']=1.-residual/target_variance if target_variance>0 else None
        self.buffer.clear()

    def weights(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict())

    def load_weights(self, data):
        self.actor.load_state_dict(data['actor'])
        self.critic.load_state_dict(data['critic'])

    @torch.no_grad()
    def clear_vehicle_inputs(self):
        """Neutralize previously inactive features on the Stage 1 to Stage 2 transfer."""
        from .environment import FEATURE_NAMES
        start=FEATURE_NAMES.index('vehicle_0_presence')
        self.actor[0].weight[:,start:].zero_()
        self.critic[0].weight[:,start:].zero_()

    def recovery(self):
        return dict(optimizer=self.optimizer.state_dict(), rollout_buffer=self.buffer, learner_rng=self.rng.get_state(),
                    metrics=self.metrics)

    def restore(self, data):
        self.load_weights(data)
        self.optimizer.load_state_dict(data['optimizer'])
        self.buffer = data['rollout_buffer']
        self.rng.set_state(data['learner_rng'])
        self.decisions, self.updates = data['decisions'], data['updates']
        self.metrics = data['metrics']


class GamePolicy:
    """Use a shared PPO checkpoint in the original game and keep the original recorder."""

    def __init__(self,path,stochastic,seed, *, threads=1):
        from .trainer import agent_from_checkpoint,read_checkpoint,PPO_FORMAT
        torch.set_num_threads(threads)
        data=read_checkpoint(path)
        if data['format']!=PPO_FORMAT:
            raise ValueError('--ppo-model requires a PPO checkpoint')
        self.policy=agent_from_checkpoint(data,data['config'])
        self.repeat=data['config']['task']['action_repeat']
        self.rng=torch.Generator().manual_seed(seed)
        self.stochastic=stochastic
        self.key=None
        self.last=None
        self.action=0

    def act(self, observation):
        from .environment import encode_observation,geometry
        frame=observation['frame']
        seed=observation['settings']['seed']
        key=(seed,observation['segment'],observation['settings']['traffic'],observation['settings']['model'])
        if key!=self.key or self.last is None or frame-self.last>=self.repeat or frame<self.last:
            _,origin,roads,danger=geometry(seed)
            vehicles=((o['id'],o['x'],o['y'],o['a'],o['vx'],o['vy'])
                      for o in observation['world']['objects'] if o['type']=='traffic' and o.get('active'))
            features=encode_observation(observation['car'],origin,roads,danger,vehicles=vehicles)
            features+=(0.,)*max(0,len(self.policy.scales)-len(features))
            self.action,info=self.policy.choose(features,stochastic=self.stochastic,rng=self.rng)
            self.probabilities=info['probabilities']
            self.key,self.last=key,frame
        return ACTIONS[self.action]
