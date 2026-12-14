"""Shared survival environment, observations, actions and frame rewards."""

from dataclasses import dataclass
from numbers import Integral
from functools import lru_cache
import math
from math import cos, hypot, sin

import numpy as np

from game.city import on_city_road
from game.simulation import Action, World, LIMIT

ACTIONS = tuple(Action(accelerate=motion == 0, brake_reverse=motion == 2, steering=steer)
                for motion in range(3) for steer in (-1., 0., 1.))
LENGTH, WIDTH = 32., 18.
COOLDOWN, WINDOW, WINDOW_CELLS = 1200, 60, 2
MOVEMENT, REVISIT_FRAMES = .0018, 720
FULL_SPEED, TAPER_START, TAPER_END = 32., 110., 155.
CONFIRM_FRAMES = 120

RANGE = 144
GRID = 3
ANGLES = tuple(i*30 for i in range(12))
DISTANCES = np.arange(0, RANGE+1, GRID)
HORIZON = 1200
ALIVE = .002
CRASH = -8.
NOVEL = .025
CELL_BUDGET = 40
NOVELTY_GRID = 20
FEATURE_NAMES = ('velocity_forward', 'velocity_right', 'steering',
                 *(f'road_exit_{a:03d}deg' for a in ANGLES),
                 *(f'obstacle_{a:03d}deg' for a in ANGLES),
                 *(f'vehicle_{i}_{name}' for i in range(2) for name in
                   ('presence','forward','right','velocity_forward','velocity_right')))
SCALES = (120.,60.,1., *((RANGE,)*24), *((1.,144.,72.,120.,60.)*2))
FOCUS_FEATURES=('focus_time_left','focus_recovery_type','focus_recovery_time',
                'focus_recovery_distance','focus_road_lateral_offset')
FOCUS_SCHEMA='survival-traffic-focus-v1'
TRAFFIC_SCHEMA='survival-traffic-v1'


def schema():
    return dict(version='survival-rays-v1',dtype='float32',names=list(FEATURE_NAMES),scales=list(SCALES),
                angles=list(ANGLES),ray_step=GRID,ray_range=RANGE,
                obstacle='Raster of buildings inflated by 12 world units plus map bounds',
                road='Positive distance to first off-road sample; negative distance to first paved sample when off-road',
                vehicle_slots='Reserved and zero-filled while traffic is disabled')


@dataclass(frozen=True)
class Spawn:
    seed: int
    x: float
    y: float
    angle: float


@lru_cache(maxsize=12)
def geometry(seed):
    world=World(seed,traffic=False)
    bound=LIMIT+34
    extent=bound+RANGE+2*GRID
    axis=np.arange(-extent,extent+1,GRID)
    roads=np.zeros((len(axis),len(axis)),dtype=bool)
    danger=np.zeros_like(roads)
    outside=np.abs(axis)>bound
    danger[outside,:]=True
    danger[:,outside]=True

    def put(layer,x,y,w,h):
        i,j=np.searchsorted(axis,[x,x+w],side='left')
        k,l=np.searchsorted(axis,[y,y+h],side='left')
        layer[i:j,k:l]=True

    for road in world.city['roads']:
        put(roads,road['x'],road['y'],road['length'],road['width'])
    for building in world.buildings:
        put(danger,building['x']-12,building['y']-12,building['length']+24,building['width']+24)
    return world,axis[0],roads,danger


def parked_schema():
    return {**schema(), 'version':'survival-parked-v1',
            'vehicle_slots':'Two nearest solid parked vehicles within 144 world units; ties by obstacle index; car-relative velocity is stationary world velocity minus ego velocity',
            'vehicle_dimensions':[LENGTH,WIDTH]}


@dataclass(frozen=True)
class ParkedCar:
    x: float
    y: float
    a: float

    def clearance(self,x,y,radius=12.):
        """Signed circle-to-oriented-box clearance in world units."""
        dx,dy=x-self.x,y-self.y
        c,s=math.cos(self.a),math.sin(self.a)
        f=abs(dx*c+dy*s)-LENGTH/2
        r=abs(-dx*s+dy*c)-WIDTH/2
        return math.hypot(max(0.,f),max(0.,r))+min(0.,max(f,r))-radius

    def display(self,index):
        return dict(id=f'parked_{index}', type='traffic', x=self.x,y=self.y,a=self.a,
                    length=LENGTH,width=WIDTH,height=17,color='#db9739',roof='#ffd38a',
                    vx=0.,vy=0.,active=True,solid=True)


class ParkedWorld(World):
    """Use the original movement integration and collision responses for static cars."""

    def __init__(self,seed,parked,traffic=False):
        self.parked=parked
        self.hit_types=set()
        super().__init__(seed,traffic=traffic)

    def collision(self,x,y,radius=12):
        hit=super().collision(x,y,radius)
        if hit:
            self.hit_types.add('world_boundary' if max(abs(x),abs(y))>LIMIT+34 else 'building')
        if any(abs(car.x-x)<radius+20 and abs(car.y-y)<radius+20 and car.clearance(x,y,radius)<0
               for car in self.parked):
            self.hit_types.add('vehicle')
            hit=True
        return hit

    def step(self,action,**kwargs):
        self.hit_types.clear()
        super().step(action,**kwargs)

    def objects(self):
        return super().objects()+[car.display(i) for i,car in enumerate(self.parked)]

    def update_traffic(self,dt):
        before=self.collisions
        super().update_traffic(dt)
        if self.collisions>before:
            self.hit_types.add('moving_vehicle')


class ActivityCredit:
    """A cell pays on one contiguous visit per cooldown, at ordinary forward speed."""

    def __init__(self,revisit_frames=REVISIT_FRAMES):
        self.revisit_frames=revisit_frames

    def reset(self):
        self.last_seen = {}
        self.cell = None
        self.eligible = False

    def step(self, frame, x, y, heading, vx, vy, onroad, collision):
        cell = Environment.cell(x, y)
        if cell != self.cell:
            self.cell = cell
            last = self.last_seen.get(cell)
            self.eligible = last is None or frame - last >= self.revisit_frames
        self.last_seen[cell] = frame
        if collision or not onroad or not self.eligible:
            return 0.
        forward = vx * cos(heading) + vy * sin(heading)
        speed = hypot(vx, vy)
        forward_credit = max(0., min(1., (forward-8.)/(FULL_SPEED-8.)))
        speed_credit = max(0., min(1., (TAPER_END-speed)/(TAPER_END-TAPER_START)))
        return MOVEMENT * forward_credit * speed_credit


class PassDetector:
    """Require a paved approach, forward vehicle-plane crossing, and sustained clearance."""

    def __init__(self, car, enabled=True):
        self.car=car
        self.enabled=enabled
        self.c,self.s=(cos(car.a),sin(car.a)) if car is not None else (0.,0.)
        self.attempt=None
        self.crossing=None
        self.confirmed=None
        self.side=None
        self.rejected=None
        self.paved_before=True
        self.previous=None
        self.crossing_along=None

    def step(self, frame, x, y, heading, vx, vy, paved, hit):
        if not self.enabled or self.car is None or self.confirmed is not None or self.rejected is not None:
            return False
        dx,dy=x-self.car.x,y-self.car.y
        along=dx*self.c+dy*self.s
        across=-dx*self.s+dy*self.c
        velocity=vx*self.c+vy*self.s
        ego_forward=vx*cos(heading)+vy*sin(heading)
        previous=self.previous
        self.previous=along
        if hit:
            self.rejected='collision'
            return False
        if self.attempt is None and -90.<along<-35. and abs(across)<46. and velocity>5. and paved:
            self.attempt=frame
        if self.attempt is None:
            return False
        if self.crossing is None:
            if -36.<=along<=28.:
                self.paved_before &= paved and abs(across)<56.
            if previous is not None and previous<=28.<along:
                if not (self.paved_before and paved and abs(across)<56. and velocity>5.
                        and self.car.clearance(x,y)>0.):
                    self.rejected='invalid_crossing'
                    return False
                self.crossing=frame
                self.crossing_along=along
                self.side=1 if across>0 else -1
            return False
        if not (paved and along>=28. and velocity>=2. and ego_forward>=5.
                and along>=previous-.05 and self.car.clearance(x,y)>0.):
            self.rejected='unsafe_after_crossing'
            return False
        if frame-self.crossing>=CONFIRM_FRAMES and along-self.crossing_along>=12.:
            self.confirmed=frame
            return True
        return False

    def events(self):
        return dict(encounter_frame=self.attempt,crossing_frame=self.crossing,pass_confirmed_frame=self.confirmed,
                    passing_side=self.side,pass_rejected=self.rejected,
                    incidental_pass=self.rejected=='invalid_crossing',
                    postpass_unconfirmed=self.crossing is not None and self.confirmed is None)


def observation_schema(name):
    if name == 'survival-rays-v1':
        return schema()
    if name == 'survival-parked-v1':
        return parked_schema()
    if name == FOCUS_SCHEMA:
        base=observation_schema(TRAFFIC_SCHEMA)
        return {**base,'version':name,'names':base['names']+list(FOCUS_FEATURES),
                'scales':base['scales']+[1.,1.,1.,1.,44.]}
    if name == TRAFFIC_SCHEMA:
        return {**parked_schema(), 'version':name,
                'vehicle_slots':'Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.'}
    raise ValueError(f'unknown observation schema {name!r}')


def place_car(world, spawn, speed):
    world.car.update(x=spawn.x, y=spawn.y, a=spawn.angle,
                     vx=cos(spawn.angle)*speed, vy=sin(spawn.angle)*speed, steer=0.)
    world.camera.update(x=spawn.x, y=spawn.y)


def nearest_parked(car, parked):
    """Return the number detected and the ten historical vehicle-slot values."""
    c, s = cos(car['a']), sin(car['a'])
    entries = []
    for index, obstacle in enumerate(parked):
        dx, dy = obstacle.x-car['x'], obstacle.y-car['y']
        distance = dx*dx+dy*dy
        if distance <= RANGE**2:
            entries.append((distance,index,dx*c+dy*s,-dx*s+dy*c))
    entries.sort()
    vx, vy = car['vx'], car['vy']
    slots = tuple(value for _,_,f,r in entries[:2]
                  for value in (1.,f,r,-(vx*c+vy*s),-(-vx*s+vy*c)))
    return len(entries), slots+(0.,)*(10-len(slots))


def active_vehicles(world):
    for i, car in enumerate(getattr(world,'parked',())):
        yield f'parked_{i}',car.x,car.y,car.a,0.,0.
    if world.traffic_on:
        for car in world.traffic:
            pose=world.traffic_pose(car)
            speed=car['speed'] if not car['blocked'] else 0.
            if car['axis']==0:
                vx,vy=car['dir']*speed,0.
            else:
                vx,vy=0.,car['dir']*speed
            yield car['id'],pose['x'],pose['y'],pose['a'],vx,vy


def nearby_vehicles(ego, vehicles):
    c,s=cos(ego['a']),sin(ego['a'])
    nearby=[]
    for key,x,y,_,vx,vy in vehicles:
        dx,dy=x-ego['x'],y-ego['y']
        d2=dx*dx+dy*dy
        if d2<=RANGE**2:
            dvx,dvy=vx-ego['vx'],vy-ego['vy']
            nearby.append((d2,key,(1.,dx*c+dy*s,-dx*s+dy*c,dvx*c+dvy*s,-dvx*s+dvy*c)))
    return sorted(nearby)


def vehicle_slots(ego, vehicles):
    slots=tuple(v for _,_,entry in nearby_vehicles(ego,vehicles)[:2] for v in entry)
    return slots+(0.,)*(10-len(slots))


class Encounters:
    """Measure closing conflicts and recoveries independently of the reward."""

    def __init__(self):
        self.active={}
        self.last={}
        self.events=[]
        self.closing=False

    def step(self, frame, ego, vehicles, distance, onroad, hit):
        self.closing=False
        if hit:
            for event in self.active.values():
                event.update(result='collision',end=frame)
            self.active.clear()
            return
        for key,x,y,_,vx,vy in vehicles:
            dx,dy=x-ego['x'],y-ego['y']
            d2=dx*dx+dy*dy
            ux,uy=vx-ego['vx'],vy-ego['vy']
            velocity2=ux*ux+uy*uy
            t=-(dx*ux+dy*uy)/velocity2 if velocity2>25. else -1.
            conflict=0.<t<=2. and d2<=110.**2 and (dx+t*ux)**2+(dy+t*uy)**2<28.**2
            self.closing |= conflict
            event=self.active.get(key)
            if event is None:
                if conflict and frame-self.last.get(key,-600)>=360:
                    event=dict(vehicle=key,start=frame,origin=[ego['x'],ego['y']],distance=distance,
                               result='unresolved',safe_frames=0)
                    self.active[key]=event
                    self.events.append(event)
            else:
                clear=not conflict and d2>32.**2 and onroad
                event['safe_frames']=event['safe_frames']+6 if clear else 0
                displacement=hypot(ego['x']-event['origin'][0],ego['y']-event['origin'][1])
                if event['safe_frames']>=90 and displacement>=40. and distance-event['distance']>=45.:
                    event.update(result='avoided',end=frame)
                elif frame-event['start']>=480:
                    event.update(result='unresolved',end=frame)
                if 'end' in event:
                    self.last[key]=frame
                    del self.active[key]


class ConflictResolution:
    """Confirm a paved pass or a turn onto a real cross street, followed by forward driving."""

    duration=72
    recovery_distance=30.

    def __init__(self,world,blocker):
        self.blocker=blocker
        self.c,self.s=cos(blocker.a),sin(blocker.a)
        self.horizontal=abs(self.c)>.5
        road_axis='y' if self.horizontal else 'x'
        cross_axis='x' if self.horizontal else 'y'
        self.road=min(world.city[f'{road_axis}_streets'],key=lambda value:abs(value-world.car[road_axis]))
        self.cross_streets=world.city[f'{cross_axis}_streets']
        self.spawn_along=self.along(world.car)
        self.phase=0
        self.frames=0
        self.progress=0.
        self.success=None
        self.start_progress=0.

    def along(self,p):
        return (p['x']-self.blocker.x)*self.c+(p['y']-self.blocker.y)*self.s

    def lateral(self,p):
        return p['y' if self.horizontal else 'x']-self.road

    def step(self,p,paved,hit):
        along=self.along(p)
        lateral=self.lateral(p)
        forward=p['vx']*cos(p['a'])+p['vy']*sin(p['a'])
        if hit or not paved or forward<8.:
            phase,position=0,0.
        elif along>=33. and abs(lateral)<=44. and p['vx']*self.c+p['vy']*self.s>=8.:
            phase,position=1,along
        elif (abs(lateral)>=55. and along>=self.spawn_along+18.
              and min(abs(p['x' if self.horizontal else 'y']-street) for street in self.cross_streets)<=32.
              and math.copysign(1.,lateral)*p['vy' if self.horizontal else 'vx']>=8.):
            phase,position=-1,abs(lateral)
        else:
            phase,position=0,0.
        if phase!=self.phase or phase==0:
            self.phase=phase
            self.frames=0
            self.start_progress=position
        self.frames+=int(phase!=0)
        self.progress=position-self.start_progress
        if self.frames>=self.duration and self.progress>=self.recovery_distance:
            self.success='pass' if phase==1 else 'detour'
        return self.success

    def observation(self,p,frame,horizon):
        return (max(0.,1-frame/horizon),float(self.phase),min(1.,self.frames/self.duration),
                min(1.,self.progress/self.recovery_distance),self.lateral(p))

    def engaged(self,p):
        distance=hypot(p['x']-self.blocker.x,p['y']-self.blocker.y)
        forward=p['vx']*cos(p['a'])+p['vy']*sin(p['a'])
        return bool(self.phase) or (distance<=110. and forward>=8. and self.along(p)>=self.spawn_along+5.)


class Environment:
    """Use the original physics at 60 Hz and expose one configurable driving task."""

    def __init__(self, settings):
        self.settings = settings
        self.schema = observation_schema(settings['schema'])
        self.horizon = settings['horizon']
        self.reward = settings['reward']
        self.finish_on_pass = settings.get('finish_on_pass', False)
        self.pass_bonus = settings.get('pass_bonus', 0.)
        self.collision_penalty=settings.get('collision_penalty',CRASH)
        if self.reward not in {'capped','renewable','active','conflict'}:
            raise ValueError(f'unknown reward {self.reward!r}')
        if self.pass_bonus and not self.finish_on_pass:
            raise ValueError('pass bonuses require a terminal pass')
        if not math.isfinite(self.collision_penalty) or self.collision_penalty>0:
            raise ValueError('collision penalty must be finite and nonpositive')

    def reset(self, scenario):
        self.scenario = scenario
        if self.reward=='conflict' and (len(scenario.parked)!=1 or scenario.traffic):
            raise ValueError('conflict resolution needs exactly one stationary obstacle')
        self.world = ParkedWorld(scenario.spawn.seed, scenario.parked,traffic=scenario.traffic)
        if scenario.traffic_limit is not None:
            self.world.traffic=self.world.traffic[:scenario.traffic_limit]
        place_car(self.world,scenario.spawn,scenario.speed)
        _,self.origin,self.roads,self.danger = geometry(scenario.spawn.seed)
        cell = self.cell(scenario.spawn.x,scenario.spawn.y)
        self.last_visit = {cell:0}
        self.visited = {cell}
        self.visits = {}
        self.novelty = 0
        self.paid_window,self.paid_cells = -1,0
        self.distance = self.moving = self.offroad = self.stationary = self.longest_stationary = 0
        self.rotation = self.left = self.right = self.intersections = 0
        self.junction = None
        self.min_clearance = RANGE
        self.minimum_vehicle_clearance = None
        self.activity = ActivityCredit(self.settings.get('movement_revisit_frames',REVISIT_FRAMES))
        self.activity.reset()
        lead = scenario.parked[0] if scenario.parked else None
        self.detector = PassDetector(lead, scenario.straight_hits)
        self.conflict=ConflictResolution(self.world,lead) if self.reward=='conflict' else None
        self.done = False
        self.encounters=Encounters()
        return self.observe()

    @staticmethod
    def cell(x,y):
        return math.floor(x/NOVELTY_GRID),math.floor(y/NOVELTY_GRID)

    def lookup(self,layer,x,y):
        ix=np.clip(np.rint((x-self.origin)/GRID).astype(int),0,layer.shape[0]-1)
        iy=np.clip(np.rint((y-self.origin)/GRID).astype(int),0,layer.shape[1]-1)
        return layer[ix,iy]

    def observe(self):
        vehicles=tuple(active_vehicles(self.world)) if self.schema['version'] in (TRAFFIC_SCHEMA,FOCUS_SCHEMA) else None
        if vehicles is not None and self.world.frame:
            p=self.world.car
            self.encounters.step(self.world.frame,p,vehicles,self.distance,
                                 bool(self.lookup(self.roads,p['x'],p['y'])),bool(self.world.hit_types))
        obs=encode_observation(self.world.car,self.origin,self.roads,self.danger,
                               self.scenario.parked,vehicles)
        self.min_clearance=min(self.min_clearance,min(obs[15:27]))
        if self.schema['version']==FOCUS_SCHEMA:
            obs+=self.conflict.observation(self.world.car,self.world.frame,self.horizon) if self.conflict else (0.,)*5
        return obs

    def _novelty(self, frame, cell, eligible):
        if self.reward == 'capped':
            if eligible and cell not in self.visited and self.novelty<CELL_BUDGET:
                self.visited.add(cell)
                self.novelty+=1
                return NOVEL
            return 0.
        window=(frame-1)//WINDOW
        if window!=self.paid_window:
            self.paid_window,self.paid_cells=window,0
        last=self.last_visit.get(cell,-COOLDOWN)
        self.last_visit[cell]=frame
        if eligible and frame-last>=COOLDOWN and self.paid_cells<WINDOW_CELLS:
            self.paid_cells+=1
            return NOVEL
        return 0.

    def step_frame(self,action):
        """Return reward parts, termination, truncation, and the physical frame event."""
        if self.done:
            raise RuntimeError('reset before stepping a finished episode')
        if isinstance(action, bool) or not isinstance(action, Integral) or not 0 <= action < len(ACTIONS):
            raise ValueError("action must be an integer from 0 to 8")
        w=self.world
        p=w.car
        x,y,a=p['x'],p['y'],p['a']
        before=w.collisions
        w.step(ACTIONS[action])
        hit=w.collisions>before
        moving=hypot(p['vx'],p['vy'])>=5.
        ix=round((p['x']-self.origin)/GRID)
        iy=round((p['y']-self.origin)/GRID)
        paved=bool(self.roads[ix,iy])
        self.distance+=hypot(p['x']-x,p['y']-y)
        self.moving+=moving
        self.offroad+=not paved
        self.stationary=0 if moving else self.stationary+1
        self.longest_stationary=max(self.longest_stationary,self.stationary)
        self.rotation+=math.remainder(p['a']-a,math.tau)
        cell=self.cell(p['x'],p['y'])
        self.visits[cell]=self.visits.get(cell,0)+int(moving)
        self.track_intersection()
        if self.conflict:
            success=self.conflict.step(p,paved,hit)
            timeout=w.frame>=self.horizon and not (hit or success)
            self.done=bool(hit or success or timeout)
            parts=dict(success=float(bool(success)),collision=-float(hit),task_timeout=-float(timeout),
                       step_cost=-.01 if not self.done and w.frame%self.settings['action_repeat']==0 else 0.)
            return parts,self.done,False,dict(collision=hit,onroad=paved,pass_confirmed=success=='pass',
                                             task_timeout=timeout,conflict_resolution=success)
        novelty=self._novelty(w.frame,cell,moving and paved and not hit)
        active=self.reward=='active'
        movement=self.activity.step(w.frame,p['x'],p['y'],p['a'],p['vx'],p['vy'],paved,hit) if active else 0.
        if self.scenario.parked:
            clearance=min(o.clearance(p['x'],p['y']) for o in self.scenario.parked)
            if self.minimum_vehicle_clearance is None or clearance<self.minimum_vehicle_clearance:
                self.minimum_vehicle_clearance=clearance
        detector_pavement=paved and (self.detector.attempt is None or on_city_road(w.city,p['x'],p['y']))
        passed=self.detector.step(w.frame,p['x'],p['y'],p['a'],p['vx'],p['vy'],detector_pavement,hit)
        terminated=hit or (passed and self.finish_on_pass)
        truncated=w.frame>=self.horizon and not terminated
        self.done=terminated or truncated
        parts=dict(alive=0. if hit else .0002 if active else ALIVE, novelty=novelty,
                   movement=movement,collision=self.collision_penalty if hit else 0.,pass_bonus=self.pass_bonus if passed else 0.)
        return parts,terminated,truncated,dict(collision=hit,onroad=paved,pass_confirmed=passed)
    def track_intersection(self):
        p=self.world.car
        x,y=p['x'],p['y']
        if self.junction is not None:
            jx,jy,entry_side,a0=self.junction
            if max(abs(x-jx),abs(y-jy))>46:
                side=self.side(x-jx,y-jy)
                if side!=entry_side:
                    self.intersections+=1
                    delta=math.remainder(p['a']-a0,math.tau)
                    self.left+=delta < -math.pi/4
                    self.right+=delta > math.pi/4
                self.junction=None
            return
        # City intersections lie at the generated street-coordinate pairs.
        jx=min(self.world.city['x_streets'],key=lambda i:abs(i-x))
        jy=min(self.world.city['y_streets'],key=lambda i:abs(i-y))
        if max(abs(x-jx),abs(y-jy))<37:
            self.junction=(jx,jy,self.side(x-jx,y-jy),p['a'])

    @staticmethod
    def side(dx,dy):
        return ('east' if dx>=0 else 'west') if abs(dx)>abs(dy) else ('south' if dy>=0 else 'north')


RAY_ANGLES=np.deg2rad(ANGLES)


def encode_observation(p, origin, roads, danger, parked=(), vehicles=None):
    angles=p['a']+RAY_ANGLES
    x=p['x']+np.cos(angles[:,None])*DISTANCES
    y=p['y']+np.sin(angles[:,None])*DISTANCES
    ix=np.clip(np.rint((x-origin)/GRID).astype(int),0,roads.shape[0]-1)
    iy=np.clip(np.rint((y-origin)/GRID).astype(int),0,roads.shape[1]-1)
    road=roads[ix,iy]
    obstacle=danger[ix,iy]

    def first(mask):
        return np.where(mask.any(axis=1),DISTANCES[mask.argmax(axis=1)],RANGE)

    road_exit=first(road!=road[:,0,None])
    if not road[0,0]:
        road_exit=-road_exit
    c,s=cos(p['a']),sin(p['a'])
    slots=nearest_parked(p,parked)[1] if vehicles is None else vehicle_slots(p,vehicles)
    return (p['vx']*c+p['vy']*s,-p['vx']*s+p['vy']*c,p['steer'],
            *map(int,road_exit),*map(int,first(obstacle)),*slots)
