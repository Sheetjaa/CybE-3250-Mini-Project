"""Run from Freeway-Drift with python -m unittest discover -s rl/tests."""
import sys
import unittest

from game import arguments
from rl.behavior import Recovery
from simulation import Action, LIMIT, World


class DeploymentTests(unittest.TestCase):
    def test_cnn_and_ppo_share_forward_speed_and_acceleration(self):
        from efficientnet_bot import EfficientNetBot, decode_actions
        from rl.environment import ACTIONS

        bot = EfficientNetBot.__new__(EfficientNetBot)
        bot.uses_pixel_boxes = False
        bot.predict_image = lambda observation, image: decode_actions([1.0], ['accelerate'], 0.5)
        cnn = bot.act_image({}, None)
        ppo = next(a for a in ACTIONS if a.accelerate and not a.steering)
        self.assertEqual(cnn, ppo)

    def test_full_drive_switches_and_recovery_mode_is_separate(self):
        from hybrid import Hybrid
        self.assertTrue(arguments([]).hybrid)
        self.assertFalse(arguments(['--efficientnet', '--recovery']).hybrid)
        self.assertFalse(arguments(['--manual']).hybrid)
        controller = Hybrid(0.08)
        # Isolate the timing rules from the trained policy’s score on a particular scene.
        controller.rl.predict = lambda observation: Action()
        controller.rl.probabilities = [1 / 9] * 9
        obs = World(8224).observe()
        cnn = Action(steering=-0.7)
        controller.cnn_result = (cnn, 1., 0.)
        self.assertEqual(controller.choose(obs), cnn)
        controller.cnn_result = (cnn, 0., 0.1)
        obs.update(frame=6, simulation_time_s=0.1)
        self.assertEqual(controller.choose(obs), cnn)
        obs.update(frame=30, simulation_time_s=0.5)
        controller.choose(obs)
        self.assertEqual((controller.active, controller.switches), ('RL', 2))
        self.assertIn('confidence lead', controller.notice)

    def test_recovery_only_and_observation_regression(self):
        self.assertFalse(arguments([]).recovery)
        world = World(8224)
        recovery = Recovery(world)
        self.assertNotIn('rl.dqn', sys.modules)
        with self.assertRaises(RuntimeError):
            recovery.command(world.observe())
        # Original actor's deterministic output on this specific observation.
        self.assertEqual(recovery.actor.predict(world.observe()), Action(accelerate=True, steering=1))
        self.assertEqual(recovery.actor.repeat, 6)

    def test_boundary_recovery_and_handoff(self):
        world = World(8224, traffic=False)
        world.car.update(x=LIMIT + 33, y=0, a=0)
        recovery = Recovery(world)
        for _ in range(60):
            world.step(Action())
            self.assertIsNone(recovery.after_step(world, Action()))
        for _ in range(30):
            action = Action(accelerate=True)
            world.step(action)
            event = recovery.after_step(world, action)
            if event:
                break
        self.assertEqual(event, 'started')
        for _ in range(12 * 60):
            action = recovery.command(world.observe())
            world.step(action)
            event = recovery.after_step(world, action)
            if event:
                break
        self.assertEqual(event, 'recovered')
        self.assertFalse(recovery.active)

    def test_stalled_contact_and_uninterrupted_forward_motion(self):
        world = World(8224, traffic=False)
        recovery = Recovery(world)
        for i in range(30):
            world.collisions += int(4 <= i < 24)
            event = recovery.after_step(world, Action())
        self.assertEqual(event, 'started')
        world.car.update(x=25, a=0, vx=5)
        for _ in range(59):
            self.assertIsNone(recovery.after_step(world, Action()))
        world.collisions += 1
        self.assertIsNone(recovery.after_step(world, Action()))
        for _ in range(59):
            self.assertIsNone(recovery.after_step(world, Action()))
        self.assertEqual(recovery.after_step(world, Action()), 'recovered')

    def test_saved_dqn_loads_offline(self):
        from rl.dqn import load_dqn
        model = load_dqn()
        self.assertEqual((model[0].in_features, model[-1].out_features), (37, 9))
