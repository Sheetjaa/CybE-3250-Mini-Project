"""Streaming version of the progress detector and recovery success test."""
from collections import deque
from math import cos, hypot, sin

from simulation import LIMIT
from .environment import active_vehicles

FPS = 60
MOTION_SPEED = 5.
ESCAPE_DISTANCE = 25.


def longitudinal(frame):
    """Velocity along the car's current heading in world units per second."""
    return frame[3]*cos(frame[2])+frame[4]*sin(frame[2])


def obstruction(frame, world, traffic):
    """Identify solid footprints ahead of the stationary car's swept path."""
    x,y,a=frame[:3]
    c,s=cos(a),sin(a)
    px,py=x+12*c,y+12*s
    found=[]
    if max(abs(px),abs(py))>=LIMIT+27:
        found.append('map boundary')
    for b in world.buildings:
        left,top=b['x'],b['y']
        right,bottom=left+b['length'],top+b['width']
        qx,qy=min(right,max(left,px)),min(bottom,max(top,py))
        if hypot(px-qx,py-qy)<=18:
            corner=min(hypot(x-vx,y-vy) for vx in (left,right) for vy in (top,bottom))<=27
            found.append('building corner' if corner else 'building obstruction')
    for car in getattr(world, 'parked', ()):
        dx,dy=car.x-x,car.y-y
        if -8<dx*c+dy*s<45 and abs(-dx*s+dy*c)<24:
            found.append('stationary vehicle')
    if traffic:
        current,previous=traffic
        old = previous
        for key, (vx, vy) in current.items():
            dx,dy=vx-x,vy-y
            if -8<dx*c+dy*s<45 and abs(-dx*s+dy*c)<24:
                ox,oy=old.get(key,(vx,vy))
                found.append('moving vehicle' if hypot(vx-ox,vy-oy)>.5 else 'stationary vehicle')
    if len(found)>1:
        return 'multiple surrounding obstacles'
    return found[0] if found else None


def sample(world, throttle=False, hit=False):
    p = world.car
    return (p['x'], p['y'], p['a'], p['vx'], p['vy'], throttle, hit)


def traffic_snapshot(world):
    return {key: (round(x, 3), round(y, 3)) for key, x, y, *_ in active_vehicles(world)}


def blocked_origin(frames, world, traffic):
    """Check the original progress detector every six frames, using at most one second."""
    half = FPS // 2
    length = half if sum(f[6] for f in frames[-half:]) >= 8 else FPS
    if len(frames) <= length:
        return None
    x, y = frames[-length-1][:2]
    recent = frames[-length:]
    contacts = sum(f[6] for f in recent)
    throttle = sum(f[5] for f in recent)
    if hypot(recent[-1][0] - x, recent[-1][1] - y) >= 8 or (contacts < 8 and throttle < 12):
        return None
    if any(hypot(f[0] - x, f[1] - y) > 10 for f in recent):
        return None
    cause = obstruction(recent[-1], world, traffic)
    if cause in ('moving vehicle', 'stationary vehicle') and contacts < 8:
        # Allow ordinary yielding to traffic.
        if throttle < 24 or not any(longitudinal(f) < -MOTION_SPEED for f in recent):
            return None
    return (x, y) if cause or contacts else None


class Recovery:
    """Observe every physics step. Only a confirmed blockage enables the actor."""

    def __init__(self, world):
        from .ppo import RecoveryActor
        self.actor = RecoveryActor()
        self.reset(world)

    def reset(self, world):
        self.frames = deque([sample(world)], maxlen=FPS + 1)
        self.previous = traffic_snapshot(world)
        self.collisions = world.collisions
        self.steps = self.elapsed = self.forward = 0
        self.origin = None
        self.action = None

    @property
    def active(self):
        return self.origin is not None

    def command(self, observation):
        if not self.active:
            raise RuntimeError('Recovery requires a confirmed obstruction')
        if self.elapsed % self.actor.repeat == 0:
            self.action = self.actor.predict(observation)
        return self.action

    def after_step(self, world, action):
        hit = world.collisions > self.collisions
        self.collisions = world.collisions
        frame = sample(world, action.accelerate, hit)
        if not self.active:
            self.frames.append(frame)
            self.steps += 1
            if self.steps % 6 == 0:
                current = traffic_snapshot(world)
                self.origin = blocked_origin(list(self.frames), world, (current, self.previous))
                self.previous = current
                if self.active:
                    return 'started'
            return None

        self.elapsed += 1
        self.forward = self.forward + 1 if not hit and longitudinal(frame) >= MOTION_SPEED else 0
        travel = hypot(frame[0] - self.origin[0], frame[1] - self.origin[1])
        if self.forward >= FPS and travel >= ESCAPE_DISTANCE:
            self.reset(world)
            return 'recovered'
        if self.elapsed >= 12 * FPS:
            self.reset(world)
            return 'timeout'
        return None
