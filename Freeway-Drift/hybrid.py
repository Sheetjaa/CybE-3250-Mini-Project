"""Select one complete driving action from EfficientNet and recovery PPO."""
from functools import lru_cache
from rl.environment import ACTIONS
from rl.ppo import RecoveryActor


def confidence(scores, thresholds):
    """Mean distance from each decision boundary, scaled to its side's range."""
    margins = []
    for key, value in scores.items():
        cutoff = thresholds[key] if isinstance(thresholds, dict) else thresholds
        margins.append(abs(value - cutoff) / (1 - cutoff if value >= cutoff else cutoff))
    return sum(margins) / len(margins)


@lru_cache(maxsize=1)
def _cnn(settings):
    from efficientnet_bot import EfficientNetBot
    return EfficientNetBot(*settings)


def prepare_cnn(settings):
    # Construct the model inside its worker so CUDA and model tensors stay local.
    _cnn(settings)


def predict_cnn(settings, observation, image):
    cnn = _cnn(settings)
    action = cnn.act_image(observation, image)
    score = confidence(cnn.probabilities, cnn.threshold)
    return action, score, observation['simulation_time_s']


class Hybrid:
    requires_render = True

    def __init__(self, margin):
        self.rl = RecoveryActor()
        self.margin = margin
        self.reset()

    def reset(self):
        self.last_frame = None
        self.active = 'RL'
        self.cnn_result = None
        self.scores = {'CNN': None, 'RL': None}
        self.switched_at = -10.0
        self.switches = 0
        self.notice = ''
        self.status = 'Waiting for CNN'

    def choose(self, observation):
        now = observation['simulation_time_s']
        frame = observation['frame']
        if self.last_frame is None or frame - self.last_frame >= self.rl.repeat or frame < self.last_frame:
            self.rl_action = self.rl.predict(observation)
            self.last_frame = frame
        # Project PPO's nine joint actions onto the CNN's four binary controls.
        scores = dict.fromkeys(('left', 'right', 'accelerate', 'brake'), 0.0)
        for p, a in zip(self.rl.probabilities, ACTIONS):
            scores['left'] += p * (a.steering < 0)
            scores['right'] += p * (a.steering > 0)
            scores['accelerate'] += p * a.accelerate
            scores['brake'] += p * a.brake_reverse
        self.scores['RL'] = confidence(scores, 0.5)
        age = now - self.cnn_result[2] if self.cnn_result else float("inf")
        fresh = age <= 0.5
        self.scores['CNN'] = self.cnn_result[1] if fresh else None
        other = 'CNN' if self.active == 'RL' else 'RL'
        if not fresh:
            winner = 'RL'
        elif (now - self.switched_at >= 0.5 and (other == "RL" or age <= 0.25) and
              self.scores[other] > self.scores[self.active] + self.margin):
            winner = other
        else:
            winner = self.active
        if self.cnn_result is None:
            self.status = 'Waiting for CNN'
        elif age > 0.25 and winner == 'RL':
            self.status = f'CNN delayed ({age*1000:.0f} ms)'
        elif now - self.switched_at < 0.5 or winner != self.active:
            self.status = 'Holding control'
        else:
            self.status = f'Lead required: {self.margin:.0%}'
        if winner != self.active:
            self.switches += 1
            reason = 'confidence lead' if fresh else 'CNN delayed'
            self.notice = f'{self.active} -> {winner}   {now:.1f}s   {reason}'
            print(f'Hybrid: {self.notice}', flush=True)
            self.active = winner
            self.switched_at = now
        return self.rl_action if self.active == 'RL' else self.cnn_result[0]
