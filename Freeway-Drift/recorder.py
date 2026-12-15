from contextlib import ExitStack
import gzip
import json
import math
from pathlib import Path
import time
import uuid

DEFAULT_MAX_RECORD_SECONDS = 480


def dump(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def frame_image(surface):
    """Convert a rendered scene to the image stored in a recording."""
    import pygame
    from PIL import Image

    width, height = surface.get_size()
    scale = min(1, 960/width, 540/height)
    size = (max(1, round(width*scale)), max(1, round(height*scale)))
    pixels = pygame.transform.smoothscale(surface, size) if scale < 1 else surface
    mode = 'RGBA' if pixels.get_flags() & pygame.SRCALPHA else 'RGB'
    return Image.frombytes(mode, size, pygame.image.tobytes(pixels, mode))


def world_with_pixel_boxes(world, size):
    """Add bounding boxes in recorded-image coordinates without mutating the scene."""
    width, height = size
    objects = []
    for obj in world['objects']:
        box = obj.get('bbox_normalized')
        pixel_box = ({key: value*(width if key.startswith('x') else height)
                      for key, value in box.items()} if box else None)
        objects.append(dict(obj, bbox_pixels=pixel_box))
    return dict(world, objects=objects)


class DrivingRecorder:
    def __init__(self, root, initial, image_interval=.2, max_seconds=DEFAULT_MAX_RECORD_SECONDS,
                 exclude_types=None, *, images_only=False):
        if not all(math.isfinite(value) and value >= 0 for value in (image_interval, max_seconds)):
            raise ValueError('recording intervals must be finite and nonnegative')
        self.exclude_types = set(exclude_types or ())
        self.images_only = images_only
        self.path = Path(root) / f'drive-{time.time_ns()}-{uuid.uuid4().hex[:6]}'
        (self.path / 'frames').mkdir(parents=True)
        self.origin = time.monotonic()
        self.epoch = time.time()*1000
        self.start_simulation = initial['simulation_time_s']
        self.interval = image_interval
        self.next_image = self.start_simulation
        self.max_seconds = max_seconds
        self.count = self.images = 0
        self.closed = False
        self.bot_keys = set()
        self.metadata = dict(schema_version=3, implementation='python', started_epoch_ms=self.epoch,
            state_cadence='one row per saved image' if images_only else 'every simulation frame',
            input_cadence='one sample per saved image' if images_only else 'input changes and lifecycle events',
            action_alignment='actions are chosen from this observation and applied to the next simulation step',
            bot_key_labels='w accelerates, s brakes or reverses, a/d indicate negative/positive steering, space is handbrake',
            coordinates='world units; radians; +forward along car heading; +right clockwise',
            relative_position='car.relative_position is (0, 0); object.relative_position.x is forward and y is right from the car center, rotated with its heading; x/y outside relative_position remain world coordinates',
            velocity='relative_velocity = object world velocity minus player world velocity, rotated into player axes',
            objects='all objects including off-screen, decorative, effects and disabled traffic; center coordinates',
            excluded_object_types=sorted(self.exclude_types),
            image_interval_s=image_interval, max_duration_s=max_seconds,
            clock='epoch_ms = started_epoch_ms + monotonic elapsed_ms; simulation_time_s is separate',
            initial_state=initial, completed=False)
        with ExitStack() as streams:
            self.frames = streams.enter_context(
                gzip.open(self.path / 'frames.jsonl.gz', 'wt', encoding='utf-8', compresslevel=1))
            self.events = streams.enter_context((self.path / 'inputs.jsonl').open('w', encoding='utf-8'))
            self._metadata()
            self.event('start')
            streams.pop_all()

    def stamp(self):
        elapsed = (time.monotonic()-self.origin)*1000
        return dict(epoch_ms=self.epoch+elapsed, elapsed_ms=elapsed)

    def _metadata(self):
        temporary = self.path / 'session.json.tmp'
        temporary.write_text(json.dumps(self.metadata, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(self.path / 'session.json')

    def event(self, kind, **details):
        if not self.closed and (not self.images_only or kind == 'sample'):
            self.events.write(dump({**self.stamp(), 'type': kind, **details})+'\n')
            self.events.flush()

    def capture(self, observation, action, surface=None, keys=(), controller='manual'):
        if self.closed:
            return False
        elapsed = observation['simulation_time_s']-self.start_simulation
        if self.max_seconds and elapsed >= self.max_seconds-1e-9:
            self.close('duration_limit', observation)
            return False
        save_image = surface is not None and observation['simulation_time_s']+1e-9 >= self.next_image
        if self.images_only and not save_image:
            return False
        world = dict(observation['world'])
        if self.exclude_types:
            world['objects'] = [obj for obj in world['objects'] if obj.get('type') not in self.exclude_types]
        row = dict(observation, **self.stamp(), record_frame=self.count, actions=action.to_dict(),
                   keys_held=sorted(keys), controller=controller, image=None, world=world)
        if save_image:
            image = frame_image(surface)
            width, height = surface.get_size()
            row['image'] = f'frames/{self.count:08d}.png'
            row.update(width=image.width, height=image.height, source_width=width, source_height=height,
                       world=world_with_pixel_boxes(world, image.size))
            image.save(self.path / row['image'], compress_level=1)
            self.images += 1
            self.next_image = observation['simulation_time_s']+self.interval
        self.frames.write(dump(row)+'\n')
        if self.images_only:
            self.event('sample', **{key: row[key] for key in (
                'record_frame', 'frame', 'segment', 'simulation_time_s', 'epoch_ms', 'elapsed_ms',
                'image', 'keys_held', 'actions', 'controller')})
        elif controller != 'manual':
            self.set_bot_keys(keys, record_frame=self.count)
        self.count += 1
        if self.count % 60 == 0:
            self.frames.flush()
        return True

    def set_bot_keys(self, keys, **details):
        if self.images_only:
            return
        keys = set(keys)
        for key in sorted(self.bot_keys - keys):
            self.bot_keys.remove(key)
            self.event('keyup', key=key, source='bot', keys_held=sorted(self.bot_keys), **details)
        for key in sorted(keys - self.bot_keys):
            self.bot_keys.add(key)
            self.event('keydown', key=key, source='bot', keys_held=sorted(self.bot_keys), **details)

    def close(self, reason='manual', final=None):
        if self.closed:
            return
        try:
            self.set_bot_keys(())
            self.event('stop', reason=reason, state=final)
        finally:
            self.closed = True
            try:
                self.frames.close()
            finally:
                self.events.close()
        self.metadata.update(completed=reason != 'error', frame_count=self.count, image_count=self.images,
                             stop_reason=reason, final_state=final)
        self._metadata()
