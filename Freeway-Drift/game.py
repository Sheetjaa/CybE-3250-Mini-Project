"""Run `python game.py` for manual play or `python game.py --bot` for the bot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import math
import secrets
from pathlib import Path
from pickle import UnpicklingError
import sys
import time

from simulation import Action, DT, MODELS, World
from recorder import DEFAULT_MAX_RECORD_SECONDS, DrivingRecorder, frame_image

DRIVE_KEYS = {'w', 'a', 's', 'd', 'up', 'down', 'left', 'right', 'space'}


def manual_action(keys):
    return Action(accelerate=bool(keys & {'w', 'up'}), brake_reverse=bool(keys & {'s', 'down'}),
                  steering=int(bool(keys & {'d', 'right'}))-int(bool(keys & {'a', 'left'})),
                  handbrake='space' in keys)


def action_keys(action):
    return {key for key, active in (
        ('w', action.accelerate), ('s', action.brake_reverse),
        ('a', action.steering < 0), ('d', action.steering > 0),
        ('space', action.handbrake),
    ) if active}


def load_policy(spec):
    module, sep, name = spec.partition(':')
    if not sep:
        raise ValueError('policy must be module:ClassName')
    return getattr(importlib.import_module(module), name)()


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bot', action='store_true', help='start with the policy controlling the car')
    p.add_argument('--policy', default='bot:BasicBot', help='importable module:ClassName with act(observation)')
    p.add_argument('--efficientnet', action='store_true', help='drive with the trained EfficientNet model')
    p.add_argument('--checkpoint', type=Path, help='EfficientNet checkpoint (default: latest trained run)')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto', help='EfficientNet inference device')
    p.add_argument('--threshold', type=float, help='override the checkpoint action probability threshold')
    p.add_argument('--threads', type=int, default=4, help='PyTorch CPU inference threads')
    p.add_argument('--ppo-model',nargs='?',const='best-gameplay',help='drive with PPO (default checkpoint when enabled: best-gameplay)')
    p.add_argument('--stochastic',action='store_true',help='sample actions from the PPO policy during play')
    p.add_argument('--headless', action='store_true', help='run without a display or real-time throttling')
    p.add_argument('--background', action='store_true',
                   help='run the bot without a window at real-time speed until interrupted')
    p.add_argument('--steps', type=int, default=None,
                   help='headless frame limit; 0 = unlimited (default: 3600, or 0 with --background)')
    p.add_argument('--render', action='store_true', help='render PNGs even in headless mode')
    p.add_argument('--record', action='store_true', help='start recording immediately')
    p.add_argument('--recordings', type=Path, default=Path(__file__).resolve().parent/'recordings')
    p.add_argument('--exclude-objects', default='',
                   help='comma-separated object types to omit from recorded world objects, e.g. tree,lamp,bench')
    p.add_argument('--image-interval', type=float, default=.2, help='seconds between PNGs; 0 = every frame')
    p.add_argument('--max-record-seconds', type=float, default=DEFAULT_MAX_RECORD_SECONDS,
                   help='simulation seconds (default: %(default)s); 0 = unlimited')
    p.add_argument('--seed', type=int, default=None, help='repeat a city seed; default: a new random city')
    p.add_argument('--car', type=int, choices=range(3), default=0)
    p.add_argument('--no-traffic', action='store_true')
    p.add_argument('--lookahead', type=float, default=140)
    p.add_argument('--width', type=int, default=1100)
    p.add_argument('--height', type=int, default=760)
    args = p.parse_args(argv)
    if args.checkpoint is not None:
        args.efficientnet = True
    if args.efficientnet:
        args.bot = True
        args.policy = 'efficientnet_bot:EfficientNetBot'
    if args.threshold is not None and not 0 < args.threshold < 1:
        p.error('threshold must be between 0 and 1')
    if args.threads < 1:
        p.error('threads must be positive')
    if args.seed is None:
        args.seed = secrets.randbits(32)
    if args.background:
        args.bot = args.headless = True
    if args.ppo_model:
        if args.efficientnet:
            p.error('--ppo-model cannot be combined with --efficientnet or --checkpoint')
        args.bot = True
        args.policy = f'ppo:{args.ppo_model}'
    if args.steps is None:
        args.steps = 0 if args.background else 3600
    if args.steps < 0 or args.width < 320 or args.height < 240:
        p.error('steps must be nonnegative; minimum window size is 320 x 240')
    if not all(math.isfinite(v) and v >= 0 for v in [args.image_interval, args.max_record_seconds]):
        p.error('recording intervals must be finite and nonnegative')
    if not math.isfinite(args.lookahead) or not 10 <= args.lookahead <= 500:
        p.error('lookahead must be in [10, 500]')
    args.exclude_objects = {value.strip() for value in args.exclude_objects.split(',') if value.strip()}
    return args


def run(args):
    world = World(args.seed, args.car, not args.no_traffic, args.lookahead)
    print(f'City seed: {world.seed}', flush=True)
    if args.efficientnet:
        from efficientnet_bot import EfficientNetBot
        policy = EfficientNetBot(args.checkpoint, args.device, args.threshold, args.threads)
    elif args.ppo_model:
        from rl.ppo import GamePolicy
        policy = GamePolicy(args.ppo_model, args.stochastic, args.seed)
    else:
        policy = load_policy(args.policy)
    model_policy = policy if args.efficientnet else None
    bot = args.bot
    recorder = None
    renderer = screen = None
    pygame = None
    keys = set()
    paused = detections = False
    reason = 'quit'

    worker = ThreadPoolExecutor(max_workers=1)
    pending = None
    held_action = Action()
    remainder = 0.0

    def start_recording():
        rec = DrivingRecorder(args.recordings, world.observe(), args.image_interval,
                             args.max_record_seconds, args.exclude_objects, images_only=renderer is not None)
        print(f'Recording: {rec.path}', flush=True)
        return rec

    try:
        if not args.headless or args.render or getattr(policy, 'requires_render', False) is True:
            if args.headless:
                import os
                os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
            import pygame as pg
            pygame = pg
            pygame.display.init()
            pygame.font.init()
            from renderer import Renderer
            renderer = Renderer((args.width, args.height))
            if not args.headless:
                screen = pygame.display.set_mode((args.width, args.height))
                pygame.display.set_caption('Freeway Drift — Python')
            clock = pygame.time.Clock()
        if args.record:
            recorder = start_recording()
        active = True
        while active and (not args.headless or not args.steps or world.frame < args.steps):
            frame_started = time.monotonic()
            if not args.headless:
                elapsed = clock.tick(60) / 1000
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        active = False
                        break
                    if event.type == pygame.WINDOWFOCUSLOST:
                        keys.clear()
                        if not bot and recorder and not recorder.closed:
                            recorder.event('release_all', reason='focus_lost')
                        if not bot:
                            paused = True
                            if recorder and not recorder.closed:
                                recorder.close('focus_lost', world.observe())
                    if event.type in (pygame.KEYDOWN, pygame.KEYUP):
                        key = pygame.key.name(event.key)
                        down = event.type == pygame.KEYDOWN
                        if key in DRIVE_KEYS and not bot and not paused:
                            changed = (key not in keys) if down else (key in keys)
                            if down:
                                keys.add(key)
                            else:
                                keys.discard(key)
                            if changed and recorder:
                                recorder.event('keydown' if down else 'keyup', key=key,
                                               source='keyboard', keys_held=sorted(keys))
                        if not down or getattr(event, 'repeat', False):
                            continue
                        # Discard predictions from before a scene or controller change.
                        if key in {'escape', 'r', 'n', 'b', 'm', 't', '1', '2', '3'}:
                            if pending is not None:
                                pending.cancel()
                                pending = None
                            held_action = Action()
                            remainder = 0.0
                            elapsed = DT
                        if key == 'escape':
                            paused = not paused
                            keys.clear()
                            if paused and recorder and not recorder.closed:
                                if not bot:
                                    recorder.event('release_all', reason='pause')
                                recorder.close('pause', world.observe())
                        elif key == 'r':
                            keys.clear()
                            world.reset()
                            if recorder:
                                recorder.event('reset', segment=world.segment)
                        elif key == 'n':
                            keys.clear()
                            if recorder and not recorder.closed:
                                if not bot:
                                    recorder.event('release_all', reason='new_city')
                                recorder.close('new_city', world.observe())
                            segment = world.segment+1
                            world = World(secrets.randbits(32), world.model_index,
                                          world.traffic_on, world.lookahead)
                            world.segment = segment
                            print(f'City seed: {world.seed}', flush=True)
                        elif key in {'b', 'm'}:
                            if key == 'm':
                                if model_policy is None:
                                    from efficientnet_bot import EfficientNetBot
                                    try:
                                        model_policy = EfficientNetBot(args.checkpoint, args.device,
                                                                       args.threshold, args.threads)
                                    except (ImportError, OSError, ValueError, RuntimeError, KeyError,
                                            EOFError, UnpicklingError) as exc:
                                        print(f'Cannot enable EfficientNet: {exc}', flush=True)
                                        continue
                                switching_to_model = policy is not model_policy
                            else:
                                switching_to_model = False
                            if recorder and not recorder.closed:
                                if bot:
                                    recorder.set_bot_keys(())
                                elif keys:
                                    recorder.event('release_all', reason='controller')
                            bot = True if switching_to_model else not bot
                            if key == 'm':
                                policy = model_policy
                                args.policy = 'efficientnet_bot:EfficientNetBot'
                            keys.clear()
                            print(f'Control: {args.policy if bot else "manual"}', flush=True)
                            if recorder:
                                recorder.event('controller', controller=args.policy if bot else 'manual')
                        elif key == 't':
                            world.traffic_on = not world.traffic_on
                            if recorder:
                                recorder.event('traffic', enabled=world.traffic_on)
                        elif key == 'g':
                            detections = not detections
                        elif key in {'1', '2', '3'}:
                            world.model_index = int(key)-1
                            world.model = MODELS[world.model_index]
                            world.car['vx'] = world.car['vy'] = 0
                            if recorder:
                                recorder.event('model', model=world.model_index)
                        elif key == 'f9' and not paused:
                            if recorder and not recorder.closed:
                                recorder.close('manual', world.observe())
                            else:
                                recorder = start_recording()
            if not active:
                break
            observation = world.observe()
            surface = renderer.draw(observation, world.model) if renderer else None
            display_keys = ()
            steps = 1
            if not paused:
                if bot and policy is model_policy and not args.headless:
                    # Sample only when the worker is free. Never queue a backlog of frames.
                    if pending is not None and pending.done():
                        held_action = pending.result()
                        pending = None
                    if pending is None:
                        pending = worker.submit(policy.act_image, observation, frame_image(surface))
                    action = held_action
                    # Preserve 60 Hz physics even when rendering misses a frame.
                    # Bound catch-up after a breakpoint or a stalled window.
                    remainder += min(elapsed, 0.2)
                    steps = int(remainder / DT)
                    remainder -= steps * DT
                elif bot:
                    action = (policy.act_frame(observation, surface)
                              if getattr(policy, 'requires_render', False) is True else policy.act(observation))
                else:
                    action = manual_action(keys)
                if not isinstance(action, Action):
                    raise TypeError('policy.act must return simulation.Action')
                if bot or screen is not None:
                    display_keys = action_keys(action)
                if recorder:
                    recorder.capture(observation, action, surface, display_keys if bot else keys,
                                     args.policy if bot else 'manual')
            if screen is not None:
                screen.blit(surface, (0, 0))
                renderer.controller_name = 'MODEL' if policy is model_policy else 'BOT'
                renderer.model_probabilities = (getattr(model_policy, 'probabilities', {})
                                                if policy is model_policy else {})
                renderer.model_thresholds = getattr(model_policy, 'threshold', 0.5)
                renderer.overlay(screen, observation, bot, paused,
                                 recorder is not None and not recorder.closed, detections, display_keys)
                pygame.display.flip()
            if not paused:
                for _ in range(steps):
                    world.step(action)
            if args.background:
                time.sleep(max(0, DT-(time.monotonic()-frame_started)))
        reason = 'steps_complete' if args.headless else 'quit'
    except KeyboardInterrupt:
        reason = 'interrupted'
        raise
    except BaseException:
        reason = 'error'
        raise
    finally:
        try:
            if recorder:
                recorder.close(reason, world.observe())
        finally:
            worker.shutdown(wait=True, cancel_futures=True)
            if pygame:
                pygame.quit()
    p = world.car
    print(f'Frames: {world.frame}; simulation: {world.time:.2f}s; '
          f'car: ({p["x"]:.1f}, {p["y"]:.1f}); collision contacts: {world.collisions}')


def main():
    import signal

    def stop_background(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_background)
    try:
        run(arguments())
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
