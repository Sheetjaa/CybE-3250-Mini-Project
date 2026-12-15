"""Run `python game.py` for hybrid driving or `python game.py --manual` to drive yourself."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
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
    p.add_argument('--manual', action='store_true', help='start with keyboard control')
    p.add_argument('--bot', action='store_true', help='start with the policy controlling the car')
    p.add_argument('--policy', help='importable module:ClassName with act(observation)')
    p.add_argument('--hybrid', action='store_true', help='switch between EfficientNet and recovery PPO')
    p.add_argument('--switch-margin', type=float, default=0.08, help='hybrid confidence lead required to switch')
    p.add_argument('--efficientnet', action='store_true', help='drive with the trained EfficientNet model')
    p.add_argument('--checkpoint', type=Path, help='EfficientNet checkpoint (default: latest trained run)')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto', help='EfficientNet inference device')
    p.add_argument('--threshold', type=float, help='override the checkpoint action probability threshold')
    p.add_argument('--threads', type=int, help='CPU inference threads (hybrid: 1, otherwise: 4)')
    p.add_argument('--recovery', action='store_true', help='enable PPO assistance only when stuck')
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
    controller = args.bot or args.background or args.efficientnet or args.checkpoint
    if args.manual and (controller or args.hybrid):
        p.error('--manual cannot be combined with an automatic driving mode')
    if not (args.headless or args.manual or args.recovery or controller or args.policy):
        args.hybrid = True
    args.policy = args.policy or 'bot:BasicBot'
    if not 0 <= args.switch_margin <= 1:
        p.error('switch margin must be between 0 and 1')
    if args.hybrid and args.recovery:
        p.error('choose --hybrid for full-drive switching or --recovery for stuck-only assistance')
    if args.checkpoint is not None or args.hybrid:
        args.efficientnet = True
    if args.efficientnet:
        args.bot = True
        args.policy = 'efficientnet_bot:EfficientNetBot'
    if args.threshold is not None and not 0 < args.threshold < 1:
        p.error('threshold must be between 0 and 1')
    if args.threads is None:
        args.threads = 1 if args.hybrid else 4
    if args.threads < 1:
        p.error('threads must be positive')
    if args.seed is None:
        args.seed = secrets.randbits(32)
    if args.background:
        args.bot = args.headless = True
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
    hybrid = None
    if args.hybrid:
        from hybrid import Hybrid, predict_cnn, prepare_cnn
        cnn_settings = (args.checkpoint, args.device, args.threshold, args.threads)
        policy = hybrid = Hybrid(args.switch_margin)
        args.policy = 'hybrid'
    elif args.efficientnet:
        from efficientnet_bot import EfficientNetBot
        policy = EfficientNetBot(args.checkpoint, args.device, args.threshold, args.threads)
    else:
        policy = load_policy(args.policy)
    recovery = None
    if args.recovery:
        from rl.behavior import Recovery
        recovery = Recovery(world)
    model_policy = policy if args.efficientnet else None
    bot = args.bot
    recorder = None
    renderer = screen = None
    pygame = None
    keys = set()
    paused = detections = False
    reason = 'quit'

    # Isolate Python-heavy world encoding from the live renderer and PPO.
    separate_cnn = hybrid is not None and not args.headless
    worker = (ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn'))
              if separate_cnn else ThreadPoolExecutor(max_workers=1))
    pending = None
    held_action = Action()
    remainder = 0.0

    def start_recording():
        rec = DrivingRecorder(args.recordings, world.observe(), args.image_interval,
                             args.max_record_seconds, args.exclude_objects, images_only=renderer is not None)
        print(f'Recording: {rec.path}', flush=True)
        return rec

    try:
        if separate_cnn:
            worker.submit(prepare_cnn, cnn_settings).result()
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
            reset_recovery = False
            if not args.headless:
                elapsed = clock.tick(30 if hybrid and bot else 60) / 1000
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
                            if hybrid:
                                hybrid.reset()
                            held_action = Action()
                            remainder = 0.0
                            elapsed = DT
                            if key != 'escape':
                                reset_recovery = True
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
                                args.policy = 'hybrid' if hybrid else 'efficientnet_bot:EfficientNetBot'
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
            if recovery and reset_recovery:
                recovery.reset(world)
            recovering = recovery is not None and recovery.active
            observation = world.observe()
            surface = renderer.draw(observation, world.model) if renderer else None
            display_keys = ()
            steps = 1
            if not paused:
                if recovering:
                    action = recovery.command(observation)
                elif bot and policy is model_policy and not args.headless:
                    # Sample only when the worker is free. Never queue a backlog of frames.
                    if pending is not None and pending.done():
                        if hybrid:
                            hybrid.cnn_result = pending.result()
                        else:
                            held_action = pending.result()
                        pending = None
                    if pending is None:
                        image = frame_image(surface)
                        if hybrid:
                            pending = worker.submit(predict_cnn, cnn_settings, observation, image)
                        else:
                            pending = worker.submit(policy.act_image, observation, image)
                    action = held_action
                    # Preserve 60 Hz physics even when rendering misses a frame.
                    # Bound catch-up after a breakpoint or a stalled window.
                    remainder += min(elapsed, 0.2)
                    steps = int(remainder / DT)
                    remainder -= steps * DT
                elif bot and hybrid:
                    hybrid.cnn_result = predict_cnn(cnn_settings, observation, frame_image(surface))
                elif bot:
                    action = (policy.act_frame(observation, surface)
                              if getattr(policy, 'requires_render', False) is True else policy.act(observation))
                else:
                    action = manual_action(keys)
                if bot and hybrid:
                    action = hybrid.choose(observation)
                if not isinstance(action, Action):
                    raise TypeError('policy.act must return simulation.Action')
                if recovering or bot or screen is not None:
                    display_keys = action_keys(action)
                if recorder:
                    controller = 'ppo:recovery' if recovering else args.policy if bot else 'manual'
                    if bot and hybrid:
                        controller = f'hybrid:{hybrid.active}'
                    recorder.capture(observation, action, surface, display_keys if bot or recovering else keys,
                                     controller)
            if screen is not None:
                screen.blit(surface, (0, 0))
                renderer.hybrid = hybrid
                renderer.controller_name = (f'HYBRID / {hybrid.active}' if hybrid else
                                            'PPO RECOVERY' if recovering else
                                            'MODEL' if policy is model_policy else 'BOT')
                renderer.model_probabilities = (getattr(model_policy, 'probabilities', {})
                                                if policy is model_policy and not recovering else {})
                renderer.model_thresholds = getattr(model_policy, 'threshold', 0.5)
                renderer.overlay(screen, observation, bot or recovering, paused,
                                 recorder is not None and not recorder.closed, detections, display_keys)
                pygame.display.flip()
            if not paused:
                for _ in range(steps):
                    world.step(action)
                    if recovery and (event := recovery.after_step(world, action)):
                        print(f'PPO recovery {event} at frame {world.frame}', flush=True)
                        if pending is not None:
                            pending.cancel()
                            pending = None
                        held_action = Action()
                        remainder = 0.0
                        if recorder and not recorder.closed:
                            recorder.set_bot_keys(())
                        break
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
