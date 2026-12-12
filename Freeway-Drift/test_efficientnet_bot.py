"""Policy interface checks; actual checkpoint smoke runs are documented in README."""
import unittest
import gzip
import json
import tempfile
import io
import os
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from efficientnet_bot import EfficientNetBot, decode_actions
from game import arguments, manual_action, run
from recorder import DrivingRecorder
from simulation import Action


class EfficientNetTests(unittest.TestCase):
    def test_m_switches_from_manual_to_model_and_back_without_reloading(self):
        os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        import pygame
        from simulation import World

        model = Mock(requires_render=True)
        model.act_frame.return_value = Action(accelerate=True)
        events = [
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m)],
            [pygame.event.Event(pygame.QUIT)],
        ]
        actions = []
        original_step = World.step

        def step(world, action):
            actions.append(action)
            original_step(world, action)

        with patch('efficientnet_bot.EfficientNetBot', return_value=model) as load, \
                patch('pygame.event.get', side_effect=events), \
                patch('pygame.time.Clock') as clock, patch.object(World, 'step', step), \
                redirect_stdout(io.StringIO()):
            run(arguments(['--seed', '1234']))
        load.assert_called_once()
        self.assertEqual(model.act_frame.call_count, 2)
        self.assertEqual(actions, [Action(accelerate=True), Action(accelerate=True),
                                   Action(), Action(accelerate=True)])
        for call in model.act_frame.call_args_list:
            self.assertIsInstance(call.args[1], pygame.Surface)
            self.assertIn('viewport', call.args[0])

    def test_predictions_follow_checkpoint_label_order_and_keyboard_semantics(self):
        labels = ['brake', 'accelerate', 'right', 'left']
        for keys, probabilities in [
            ({'w', 'a'}, [0.1, 0.9, 0.2, 0.8]),
            ({'s', 'd'}, [0.9, 0.1, 0.8, 0.2]),
            ({'a', 'd', 'w'}, [0.1, 0.9, 0.8, 0.8]),
            (set(), [0.1] * 4),
        ]:
            with self.subTest(keys=keys):
                self.assertEqual(decode_actions(probabilities, labels, 0.5), manual_action(keys))

    def test_brake_suppresses_acceleration_when_both_clear_their_thresholds(self):
        labels = ['brake', 'accelerate', 'right', 'left']
        thresholds = dict(brake=.8, accelerate=.4, right=.66, left=.54)
        self.assertEqual(decode_actions([.85, .95, .75, .1], labels, thresholds),
                         Action(brake_reverse=True, steering=1))
        self.assertEqual(decode_actions([.79, .95, .75, .1], labels, thresholds),
                         Action(accelerate=True, steering=1))

    def test_live_frame_matches_recorded_pixels_and_boxes(self):
        import pygame
        from PIL import Image

        surface = pygame.Surface((1100, 760))
        surface.fill('navy')
        pygame.draw.rect(surface, 'orange', (100, 200, 300, 400))
        box = dict(x_min=.1, y_min=.2, x_max=.4, y_max=.8)
        scene = dict(simulation_time_s=0, world={'objects': [{'bbox_normalized': box}]})
        bot = EfficientNetBot.__new__(EfficientNetBot)
        bot.uses_pixel_boxes = True
        bot.predict_image = Mock(return_value=Action(accelerate=True))
        with tempfile.TemporaryDirectory() as directory:
            recorder = DrivingRecorder(directory, scene)
            recorder.capture(scene, Action(), surface)
            recorder.close()
            with gzip.open(recorder.path / 'frames.jsonl.gz', 'rt') as stream:
                row = json.loads(stream.readline())
            action = bot.act_frame(scene, surface)
            self.assertEqual(action, Action(accelerate=True, acceleration_scale=1.5))
            live_scene, live_image = bot.predict_image.call_args.args
            with Image.open(recorder.path / row['image']) as recorded_image:
                self.assertEqual(live_image.size, recorded_image.size)
                self.assertEqual(live_image.tobytes(), recorded_image.tobytes())
        self.assertEqual(live_scene['world'], row['world'])
        self.assertEqual(scene['world']['objects'], [{'bbox_normalized': box}])

    def test_checkpoint_option_starts_model_control(self):
        args = arguments(['--checkpoint', 'model.pt', '--headless'])
        self.assertTrue(args.bot)
        self.assertTrue(args.efficientnet)
        self.assertEqual(args.policy, 'efficientnet_bot:EfficientNetBot')
        self.assertFalse(arguments([]).efficientnet)


if __name__ == '__main__':
    unittest.main()
