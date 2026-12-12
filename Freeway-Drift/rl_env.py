"""Headless waypoint task using Freeway Drift's existing simulation."""

import argparse
import math
from numbers import Integral
import random
from typing import NamedTuple

from simulation import Action, World


WAYPOINT = (0.0, -120.0)
GOAL_RADIUS = 12.0
DEFAULT_SEED = 8224
DEFAULT_MAX_STEPS = 600

# Actions 0–2 accelerate, 3–5 coast, and 6–8 brake or reverse.
# Each group is ordered left, straight, right.
ACTIONS = (
    Action(accelerate=True, steering=-1.0),
    Action(accelerate=True),
    Action(accelerate=True, steering=1.0),
    Action(steering=-1.0),
    Action(),
    Action(steering=1.0),
    Action(brake_reverse=True, steering=-1.0),
    Action(brake_reverse=True),
    Action(brake_reverse=True, steering=1.0),
)
ACCELERATE_STRAIGHT = 1


class Observation(NamedTuple):
    """Car-relative offsets and velocities in game units, plus current steering."""

    waypoint_forward: float
    waypoint_right: float
    velocity_forward: float
    velocity_right: float
    steering: float


class WaypointEnv:
    """Reach the waypoint with traffic disabled and one physics frame per action.

    Reward is the fraction of the starting distance closed this step, with
    +1 for reaching the goal and -1 for a collision. A timeout truncates the
    episode. Use reset() before the first step and between episodes.
    """

    def __init__(self, *, seed=DEFAULT_SEED, max_steps=DEFAULT_MAX_STEPS):
        if isinstance(max_steps, bool) or not isinstance(max_steps, Integral) or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        self.seed = seed
        self.max_steps = max_steps
        self.world = None
        self._episode_over = True

    def reset(self, *, seed=None):
        if seed is not None:
            self.seed = seed
        self.world = World(seed=self.seed, traffic=False)
        observation = self._observe()
        self._start_distance = math.hypot(observation.waypoint_forward, observation.waypoint_right)
        self._distance = self._start_distance
        self._episode_over = False
        return observation, self._info('running')

    def step(self, action_id):
        if self._episode_over:
            raise RuntimeError('Call reset() before starting a new episode.')
        if (
            isinstance(action_id, bool)
            or not isinstance(action_id, Integral)
            or not 0 <= action_id < len(ACTIONS)
        ):
            raise ValueError(f'action_id must be an integer from 0 to {len(ACTIONS) - 1}')

        collisions_before = self.world.collisions
        self.world.step(ACTIONS[action_id])
        observation = self._observe()
        distance = math.hypot(observation.waypoint_forward, observation.waypoint_right)
        reward = (self._distance - distance) / self._start_distance
        self._distance = distance

        collided = self.world.collisions > collisions_before
        reached_goal = distance <= GOAL_RADIUS
        terminated = collided or reached_goal
        truncated = not terminated and self.world.frame >= self.max_steps
        self._episode_over = terminated or truncated

        outcome = 'running'
        if collided:
            outcome = 'collision'
            reward -= 1.0
        elif reached_goal:
            outcome = 'goal'
            reward += 1.0
        elif truncated:
            outcome = 'timeout'

        return observation, reward, terminated, truncated, self._info(outcome)

    def _observe(self):
        car = self.world.car
        dx, dy = WAYPOINT[0] - car['x'], WAYPOINT[1] - car['y']
        vx, vy = car['vx'], car['vy']
        cosine, sine = math.cos(car['a']), math.sin(car['a'])
        return Observation(
            waypoint_forward=dx * cosine + dy * sine,
            waypoint_right=-dx * sine + dy * cosine,
            velocity_forward=vx * cosine + vy * sine,
            velocity_right=-vx * sine + vy * cosine,
            steering=car['steer'],
        )

    def _info(self, outcome):
        return {
            'outcome': outcome,
            'distance_to_goal': self._distance,
            'steps': self.world.frame,
            'collisions': self.world.collisions,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', choices=('straight', 'random'), default='straight',
                        help='hold accelerate straight or sample an action each frame')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                        help='seed for city generation and random actions')
    parser.add_argument('--max-steps', type=int, default=DEFAULT_MAX_STEPS,
                        help='frame limit for the episode (default: %(default)s)')
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error('--max-steps must be a positive integer')

    env = WaypointEnv(seed=args.seed, max_steps=args.max_steps)
    rng = random.Random(args.seed)
    env.reset()
    total_reward = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        action_id = rng.randrange(len(ACTIONS)) if args.agent == 'random' else ACCELERATE_STRAIGHT
        _, reward, terminated, truncated, info = env.step(action_id)
        total_reward += reward

    print(f"{info['outcome'].capitalize()} at frame {info['steps']}. "
          f"Collision contacts {info['collisions']}.")
    print(f"Distance to waypoint {info['distance_to_goal']:.2f} units. "
          f"Total reward {total_reward:.3f}.")


if __name__ == '__main__':
    main()
