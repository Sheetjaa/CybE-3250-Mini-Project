"""Freeway Drift PPO training and experiment history.

Source: survival-dqn-experiment, commit f0911531. Training and evaluation
require explicit calls to train_main(argv) or evaluate_main().

Dependencies: Python 3.10+, NumPy, PyTorch with weights_only support, and the
original city.py, simulation.py and rl/dqn.py. Running experiments also needs
the branch's plotting helpers (Matplotlib), model registries and run inputs
(checkpoints, manifests and certified recovery cases). The audit uses POSIX
fcntl. The default PPO config is embedded. The appendix records resolved runs.
"""

# --- Curriculum results and model selection ----------------------------------

# Stage 1 — Learn sustained driving on clear roads. Seed 8224 survived 18/18
# fixed starts but failed the repetition gate. A retry increased the revisit
# cooldown from 12 to 45 seconds and passed at 200k decisions. The longer run
# makes the cooldown effect hard to isolate. Seed 9199 passed at 100k. Both
# passed 12/12 fixed gates, with some repetition on fresh starts.

# Stage 2 — Avoid 12 parked cars while retaining clear-road driving. Early
# contacts prompted a wider training bypass (12–24 to 25–34 units). Both runs
# passed 13/16 gates, with 10/18 and 9/18 fixed survival. Follow-ups varied
# density, vehicle-feature initialization and collision cost. Nine-second
# clearance drills qualified seed 9199 (22/24), but its return to 60-second
# survival still missed avoidance and activity gates. Stage 2 never promoted.

# Stage 3 — Transfer directly from Stage 1 to learn avoidance with 10 moving
# cars. Seed 8224 passed all 16 gates at 80k, including clear-road retention,
# and survived 17/18. This became best-curriculum.pt. Seed 9199 did not pass.

# Stage 4 — Restore 25-car traffic. The direct branch survived 18/18 at 40k
# and 80k but missed repetition and retention gates. Fresh greedy play later
# passed the standalone gates. Formal Stage 4 stayed unpromoted. Mixed-traffic
# training produced a playable fallback that missed survival and collision gates.

# General navigation — Warm-start from lr1-100k and train on 25-car traffic.
# All 67 audited contact vehicles were visible, supporting reuse of the 37
# inputs. The 60k snapshot passed all gameplay gates (45/50 fixed survival,
# 95.7% clearance) and became best-gameplay.pt, copied as general-navigation.pt.
# Independent greedy survival was 45/50 at 60 s, 36/50 at 120 s and 6/10 at
# 300 s. Parked survival was 10/18 and Stage 2 retention still failed.
# A later refinement improved five-minute survival but repeated routes more.

# Specialized recovery — Fine-tune navigation on certified contact and
# near-obstruction starts to teach sustained, contact-free forward driving.
# The 40k snapshot recovered 56/60 fixed cases in both modes and became the
# deployed recovery.pt. On the same untouched suite, greedy recovery improved
# from 64/120 (navigation) to 105/120 (recovery). The wall-heavy follow-up
# reached 125/140. Building faces remained weakest (26/40 on that suite).
# The wall-focused refinement lost 10 points on deterministic corner recovery.

# History: rl/experiments/ppo-{8224-stage-2-retry,final-comparison,
# gameplay-optimization,specialized-recovery,recovery-refined}/REPORT.md.
# Checkpoint provenance: rl/models/ppo/index.json.

# --- PPO defaults and presets (rl/configs/ppo.json) ---------------------------

PPO_CONFIG_JSON = r'''
{
  "seed": 8224,
  "confirmation_seed": 9199,
  "decisions": 100000,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validate_every": 20000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [25, 34],
  "agent": {
    "lr": 0.0003, "gamma": 0.99, "gae_lambda": 0.95, "clip": 0.2,
    "entropy_coef": 0.01, "value_coef": 0.5,
    "rollout": 2048, "minibatch": 64, "epochs": 10,
    "max_grad_norm": 0.5, "normalize_advantage": true
  },
  "promotion": {
    "survival": 0.90, "moving": 0.75, "latter_moving": 0.70, "consistent_moving": 0.80,
    "stop_p90_seconds": 10.0, "parking_max": 0.10, "local_max": 0.10, "offroad_max": 0.15,
    "reverse_max": 0.15, "distance_min": 600, "coverage_min": 25, "interior_min": 0.30,
    "with_encounter_min": 0.40, "avoidance_min": 0.65, "vehicle_collision_max": 0.10
  },
  "task_defaults": {"schema": "survival-traffic-v1", "action_repeat": 6, "horizon": 3600, "reward": "active"},
  "presets": {
    "sustained-revisit": {"stage": 1, "task": {"movement_revisit_frames": 2700}},
    "obstacle-practice": {"stage": 2, "task": {"obstacle_curriculum": true}},
    "obstacle-practice-zero": {"stage": 2, "task": {"obstacle_curriculum": true, "zero_vehicle_transfer": true}},
    "obstacle-practice-less-penalty": {"stage": 2, "task": {"obstacle_curriculum": true, "collision_penalty": -2, "validation_collision_penalty": -8}},
    "moving-pilot": {"stage": 3, "task": {"transfer_from_stage": 1, "traffic_limit": 10, "avoidance_extension": true}},
    "mixed-gameplay": {"stage": 4, "run": {"validate_every": 10000, "maximum_decisions": 100000},
      "task": {"training_mix": {"full": 60, "moving": 25, "clear": 10, "parked": 5}}},
    "gameplay-optimization": {"stage": 4, "run": {"maximum_decisions": 100000},
      "task": {"gameplay_tuning": true}},
    "gameplay-refinement": {"stage": 4, "run": {"validate_every": 10000},
      "task": {"gameplay_tuning": true, "horizon": 7200}},
    "specialized-recovery": {"stage": 4,
      "run": {"decisions": 50000, "maximum_decisions": 100000, "validate_every": 10000},
      "task": {"specialized_recovery": true, "horizon": 720}},
    "recovery-refinement": {"stage": 4,
      "run": {"decisions": 30000, "maximum_decisions": 30000, "validate_every": 5000,
        "recovery_retention_margin": 0.05, "recovery_wall_gain": 0.10,
        "training_mix": {"building obstruction": 40, "building corner": 20, "map boundary": 15,
          "stationary vehicle": 10, "moving vehicle": 10, "multiple surrounding obstacles": 5}},
      "task": {"specialized_recovery": true, "horizon": 720}},
    "conflict-focus": {"stage": 2, "task": {"schema": "survival-traffic-focus-v1", "reward": "conflict", "horizon": 540,
      "focus_cases": 24, "focus_gates": {"success": 0.80, "collision_max": 0.10, "side_success": 0.75}}}
  },
  "stages": {
    "1": {"name": "traffic-free survival", "mode": "clear"},
    "2": {"name": "stationary obstacle avoidance", "mode": "parked", "parked_density": 12,
          "practice_densities": [1, 3, 6, 12], "practice_clear_fraction": 0.25, "diagnostic_episodes": 18,
          "practice_gates": {"survival": 0.80, "with_encounter": 0.50, "avoidance": 0.65,
                             "pass_or_detour": 0.40, "parking_max": 0.15, "local_max": 0.15}},
    "3": {"name": "moving traffic avoidance", "mode": "moving", "traffic_limit": 10},
    "4": {"name": "full gameplay survival", "mode": "full", "default_start_fraction": 0.5}
  }
}
'''


# --- 1. Experiment paths (rl/__init__.py) ---

import json
import os
from pathlib import Path

GAME_ROOT = Path(__file__).resolve().parent
ROOT = GAME_ROOT / 'rl'
RELOCATED = {'configs', 'models', 'experiments', 'visualization', 'tests', 'train.py', 'evaluate.py', 'benchmark.py'}


def resolve_path(value):
    """Accept current paths and the old game-root paths saved in experiment metadata."""
    path = Path(value).expanduser()
    if path.exists():
        return path
    if not path.is_absolute() and path.parts[:1] == (GAME_ROOT.name,):
        relative = Path(*path.parts[1:])
    else:
        try:
            relative = path.resolve().relative_to(GAME_ROOT)
        except ValueError:
            relative = path
    if not relative.is_absolute() and relative.parts and relative.parts[0] in RELOCATED:
        return ROOT / relative
    return path


def archive_root():
    location = os.getenv('FREEWAY_ARCHIVE')
    if location:
        return Path(location).expanduser().resolve()
    index = json.loads((ROOT / 'experiments/archive.json').read_text())
    return (GAME_ROOT / index['snapshot']).resolve()


# --- 2. Driving actions, observations and rewards (rl/environment.py) ---
# Shared physics, range rays and vehicle slots. Focused practice adds five inputs.

from dataclasses import dataclass
from numbers import Integral
from functools import lru_cache
import math
from math import cos, hypot, sin

import numpy as np

from city import on_city_road
from simulation import Action, World, LIMIT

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
RAY_DISTANCES = np.arange(0, RANGE+1, GRID)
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
    x=p['x']+np.cos(angles[:,None])*RAY_DISTANCES
    y=p['y']+np.sin(angles[:,None])*RAY_DISTANCES
    ix=np.clip(np.rint((x-origin)/GRID).astype(int),0,roads.shape[0]-1)
    iy=np.clip(np.rint((y-origin)/GRID).astype(int),0,roads.shape[1]-1)
    road=roads[ix,iy]
    obstacle=danger[ix,iy]

    def first(mask):
        return np.where(mask.any(axis=1),RAY_DISTANCES[mask.argmax(axis=1)],RANGE)

    road_exit=first(road!=road[:,0,None])
    if not road[0,0]:
        road_exit=-road_exit
    c,s=cos(p['a']),sin(p['a'])
    slots=nearest_parked(p,parked)[1] if vehicles is None else vehicle_slots(p,vehicles)
    return (p['vx']*c+p['vy']*s,-p['vx']*s+p['vy']*c,p['steer'],
            *map(int,road_exit),*map(int,first(obstacle)),*slots)


# --- 3. Curriculum scenarios (rl/scenarios.py) ---
# Clear roads, parked cars, moving traffic and full traffic use separate test starts.

from dataclasses import dataclass, replace
import math
import random

from simulation import ROAD
from city import on_city_road

ACCELERATE_STRAIGHT = 1
TRAIN_CITIES = (8224, 8291, 8411, 8423, 8461, 8477, 8491)
VALID_CITIES = (8407, 8501, 8537)
LEGACY_TEST_CITIES = (8513, 8719, 8831)
NEW_TEST_CITIES = (8877, 8933, 9017)
STAGES = ('partial', 'near-center', 'frontal')
OFFSETS = ((16., 20.), (8., 14.), (0., 4.))
DISTANCES = ((72., 106.), (82., 120.), (88., 134.))
SPEEDS = ((12., 28.), (8., 35.), (0., 40.))
HEADINGS = (3., 4., 5.)

def sample_spawn(rng,cities):
    seed=rng.choice(cities)
    world,*_=geometry(seed)
    for _ in range(500):
        r=rng.choice(world.city['roads'])
        horizontal=r['width']==ROAD
        x=r['x']+r['length']/2
        y=r['y']+r['width']/2
        longitudinal=rng.uniform(-40.,40.)
        lateral=rng.uniform(-15.,15.)
        x+=longitudinal if horizontal else lateral
        y+=lateral if horizontal else longitudinal
        heading=rng.choice((0.,math.pi) if horizontal else (-math.pi/2,math.pi/2))
        heading+=math.radians(rng.uniform(-15.,15.))
        if not world.collision(x,y,radius=21):
            return Spawn(seed,x,y,heading)
    raise RuntimeError('could not sample a collision-free spawn')


def start(rng,cities):
    spawn=sample_spawn(rng,cities)
    # Wider headings on the same safe road spawn distribution.
    return replace(spawn,angle=spawn.angle+math.radians(rng.uniform(-20.,20.)))


def suites():
    old_rng=random.Random(9157)
    new_rng=random.Random(31_077)
    validation_rng=random.Random(28_211)
    return dict(original=[sample_spawn(old_rng,LEGACY_TEST_CITIES) for _ in range(30)],
                fresh=[start(new_rng,(seed,)) for seed in NEW_TEST_CITIES for _ in range(5)],
                validation=[start(validation_rng,(seed,)) for seed in VALID_CITIES for _ in range(6)])


def boundary(city,x,y,width=44):
    x0,x1=city['x_streets'][0],city['x_streets'][-1]
    y0,y1=city['y_streets'][0],city['y_streets'][-1]
    return min(abs(x-x0),abs(x-x1),abs(y-y0),abs(y-y1))<=width


@dataclass(frozen=True)
class Approach:
    spawn: Spawn
    parked: tuple
    group: str
    stage: str = 'clear'
    speed: float = 0.
    side: int = 0
    offset: float = 0.
    distance: float = 0.
    straight_hits: bool = False
    traffic: bool = False
    traffic_limit: int | None = None


def straight_hits(world, scenario):
    """Physics-only null trajectory. Its actions and frames never enter replay."""
    place_car(world,scenario.spawn,scenario.speed)
    car=scenario.parked[0]
    c,s=math.cos(car.a),math.sin(car.a)
    for _ in range(156):
        world.step(ACTIONS[ACCELERATE_STRAIGHT])
        if world.collisions:
            return 'vehicle' in world.hit_types
        p=world.car
        if (p['x']-car.x)*c+(p['y']-car.y)*s>28:
            break
    return False


def make_approach(rng, cities, stage, side, group, near_junction=False):
    if stage=='clear':
        return Approach(start(rng,cities),(),'clear')
    index=STAGES.index(stage)
    for _ in range(300):
        seed=rng.choice(cities)
        base,*_=geometry(seed)
        road=rng.choice(base.city['roads'])
        mx,my=road['x']+road['length']/2,road['y']+road['width']/2
        if boundary(base.city,mx,my,1.)!=(group=='boundary'):
            continue
        angle=rng.choice((0.,math.pi) if road['axis']=='x' else (math.pi/2,-math.pi/2))
        c,s=math.cos(angle),math.sin(angle)
        along=rng.uniform(-105.,-75.) if near_junction else rng.uniform(-13.,30.)
        ego_side=rng.uniform(-4.,4.)
        offset=side*rng.uniform(*OFFSETS[index])
        distance=rng.uniform(*DISTANCES[index])
        speed=rng.uniform(*SPEEDS[index])
        hx,hy=mx+c*along,my+s*along
        car=ParkedCar(hx-s*(ego_side+offset),hy+c*(ego_side+offset),angle)
        spawn=Spawn(seed,hx-c*distance-s*ego_side,hy-s*distance+c*ego_side,
                    angle+math.radians(rng.uniform(-HEADINGS[index],HEADINGS[index])))
        # Check paved clearance opposite the obstacle without producing a policy route.
        corridor=-side*rng.uniform(28.,33.)
        points=[(hx+c*d-s*corridor,hy+s*d+c*corridor) for d in range(-55,61,5)]
        if (base.collision(spawn.x,spawn.y,15.) or not on_city_road(base.city,spawn.x,spawn.y)
                or not all(on_city_road(base.city,x,y) and not base.collision(x,y,13.)
                           and car.clearance(x,y,13.)>1. for x,y in points)):
            continue
        obstacle=Approach(spawn,(car,),group,'junction' if near_junction else stage,speed,side,offset,distance,True)
        world=ParkedWorld(seed,(car,))
        if straight_hits(world,obstacle):
            return obstacle
    raise ValueError(f'no feasible {stage}/{group} approach for side {side}')


def suite(seed, cities, stage, per_side=12):
    rng=random.Random(seed)
    clear=[make_approach(rng,cities,'clear',0,'clear') for _ in range(8)]
    return clear+[make_approach(rng,cities,stage,side,('boundary','interior')[i%2])
                  for side in (-1,1) for i in range(per_side)]


def sample(settings, rng, episode, cities=TRAIN_CITIES):
    """Generate clear or mirrored blocker starts with a configurable clear share."""
    clear_fraction=settings.get('clear_fraction',.25)
    clear_so_far=math.floor(episode*clear_fraction)
    if settings['mode']=='clear' or math.floor((episode+1)*clear_fraction)>clear_so_far:
        return Approach(start(rng,cities),(),'clear')
    side=-1 if (episode-clear_so_far)%2 else 1
    return make_approach(rng,cities,settings.get('difficulty','partial'),side,rng.choice(('boundary','interior')))


def validation_suite(settings, seed=91283):
    if settings['mode']=='clear':
        return [Approach(s, (), 'clear') for s in suites()['validation']]
    return suite(seed,VALID_CITIES,settings.get('difficulty','partial'))


def single_vehicle_start(rng,cities):
    """Sample one paved approach with room to stop or pass on the open side."""
    for _ in range(400):
        seed=rng.choice(cities)
        world=geometry(seed)[0]
        road=rng.choice(world.city['roads'])
        horizontal=road['axis']=='x'
        length=road['length'] if horizontal else road['width']
        distance=rng.uniform(112.,141.)
        if length<distance+65.:
            continue
        center=(road['x']+road['length']/2,road['y']+road['width']/2)
        angle=rng.choice((0.,math.pi) if horizontal else (-math.pi/2,math.pi/2))
        c,s=math.cos(angle),math.sin(angle)
        middle=rng.uniform(-15.,15.)
        offset=rng.choice((-1,1))*rng.uniform(11.,18.)
        ego_offset=offset+rng.uniform(-4.,4.)
        def at(forward,right):
            return center[0]+forward*c-right*s,center[1]+forward*s+right*c
        x,y=at(middle-distance/2,ego_offset)
        ox,oy=at(middle+distance/2,offset)
        obstacle=ParkedCar(ox,oy,angle)
        bypass=offset-math.copysign(29.,offset)
        footprint=[at(middle+distance/2+d,bypass+edge)
                   for d in (-35.,0.,35.) for edge in (-12.,12.)]
        if (world.collision(x,y,18.) or world.collision(ox,oy,18.)
                or not on_city_road(world.city,x,y) or not on_city_road(world.city,ox,oy)
                or not all(on_city_road(world.city,px,py) for px,py in footprint)):
            continue
        return (Spawn(seed,x,y,angle+math.radians(rng.uniform(-3.,3.))),
                obstacle,rng.uniform(10.,24.),distance,offset)
    raise RuntimeError('could not sample a paved single-obstacle approach')


def survival_scenario(settings,rng,cities):
    """Unrouted starts with optional distributed parked or original moving traffic."""
    mode=settings['mode']
    spawn=start(rng,cities)
    world=geometry(spawn.seed)[0]
    if mode=='clear':
        return Approach(spawn,(),'clear')
    if mode=='parked':
        nearest=sorted(world.city['roads'],key=lambda road:
            math.hypot(spawn.x-road['x']-road['length']/2,spawn.y-road['y']-road['width']/2))
        candidates=[nearest[0],*rng.sample(nearest[1:],min(len(nearest)-1,settings['parked_density']-1))]
        parked=[]
        side=rng.choice((-1,1))
        for i,road in enumerate(candidates):
            # Place roadside obstructions along ordinary roads.
            direction=road['axis']=='x'
            cx=road['x']+road['length']/2
            cy=road['y']+road['width']/2
            length=road['length'] if direction else road['width']
            along=rng.uniform(-.3*length,.3*length)
            if i==0:
                along=(spawn.x-cx if direction else spawn.y-cy)+rng.uniform(68.,110.)*rng.choice((-1,1))
                along=max(-.42*length,min(.42*length,along))
            lateral=side*rng.uniform(*(settings.get('near_obstacle_offset',(12.,24.)) if i==0 else (12.,24.)))
            side=-side
            car=ParkedCar(cx+(along if direction else lateral),cy+(lateral if direction else along),
                          0. if direction else math.pi/2)
            if (on_city_road(world.city,car.x,car.y) and not world.collision(car.x,car.y,18.)
                    and car.clearance(spawn.x,spawn.y)>8.
                    and all(math.hypot(car.x-other.x,car.y-other.y)>49. for other in parked)):
                parked.append(car)
        return Approach(spawn,tuple(parked),'parked')
    if mode not in {'moving','full'}:
        raise ValueError(f'unknown survival mode {mode!r}')
    if mode=='full' and rng.random()<settings.get('default_start_fraction',.5):
        spawn=Spawn(spawn.seed,0.,30.,-math.pi/2)
    else:
        traffic=world.traffic[:settings.get('traffic_limit')]
        for _ in range(100):
            if all(math.hypot(spawn.x-p['x'],spawn.y-p['y'])>40.
                   for p in map(world.traffic_pose,traffic)):
                break
            spawn=start(rng,(spawn.seed,))
        else:
            raise RuntimeError('could not sample a start clear of live traffic')
    return Approach(spawn,(),mode,traffic=True,traffic_limit=settings.get('traffic_limit'))


def obstacle_practice(settings,rng,cities,density):
    """Use the same unrouted survival task with one nearby car and optional background cars."""
    spawn,lead,speed,distance,offset=single_vehicle_start(rng,cities)
    parked=[lead]
    if density>1:
        extra=survival_scenario(dict(settings,parked_density=density),rng,(spawn.seed,)).parked
        parked.extend(car for car in extra if car.clearance(spawn.x,spawn.y)>35.
                      and math.hypot(car.x-lead.x,car.y-lead.y)>55.)
    return Approach(spawn,tuple(parked[:density]),'obstacle-practice','roomy',speed,
                    1 if offset>0 else -1,offset,distance)


def obstacle_suite(settings,count,density=1):
    rng=random.Random(61_327)
    return [obstacle_practice(settings,rng,(VALID_CITIES[i%len(VALID_CITIES)],),density) for i in range(count)]


def focus_scenario(rng,cities,index):
    """Balanced bypass sides with varied midblock and junction approaches."""
    side=(-1,1)[index%2]
    group=('interior','boundary')[(index//2)%2]
    near_junction=(index//4)%2==1
    return make_approach(rng,cities,rng.choice(('partial','near-center')),side,group,near_junction)


def focus_suite(name,count):
    seed,cities={'validation':(54_139,VALID_CITIES),'original':(74_231,LEGACY_TEST_CITIES),
                 'fresh':(63_257,NEW_TEST_CITIES)}[name]
    rng=random.Random(seed)
    return [focus_scenario(rng,(cities[(i+i//4)%len(cities)],),i) for i in range(count)]


def survival_suite(settings, suite_name, count):
    seeds={'validation':(28_211,VALID_CITIES),'original':(9_157,LEGACY_TEST_CITIES),
           'fresh':(31_077,NEW_TEST_CITIES)}
    seed,cities=seeds[suite_name]
    rng=random.Random(seed)
    return [survival_scenario(settings,rng,(cities[i%len(cities)],)) for i in range(count)]


def from_dict(data):
    """Load the current approach format or the original parked scenario manifest."""
    extras={k:v for k,v in data.items() if k not in {'spawn','parked','group','traffic_positions'}}
    return Approach(Spawn(**data['spawn']),tuple(ParkedCar(**car) for car in data['parked']),
                    data['group'],**extras)


# --- 4. Actor, critic and PPO updates (rl/ppo.py) ---
# Separate 64 × 64 Tanh networks. GAE bootstraps at time limits and resets per episode.

from statistics import mean

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F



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

    def __init__(self,path,stochastic,seed):
        torch.set_num_threads(1)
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
        frame=observation['frame']
        seed=observation['settings']['seed']
        key=(seed,observation['segment'],observation['settings']['traffic'],observation['settings']['model'])
        if key!=self.key or self.last is None or frame-self.last>=self.repeat or frame<self.last:
            _,origin,roads,danger=geometry(seed)
            vehicles=((o['id'],o['x'],o['y'],o['a'],o['vx'],o['vy'])
                      for o in observation['world']['objects'] if o['type']=='traffic' and o.get('active'))
            features=encode_observation(observation['car'],origin,roads,danger,vehicles=vehicles)
            features+=(0.,)*max(0,len(self.policy.scales)-len(features))
            self.action,_=self.policy.choose(features,stochastic=self.stochastic,rng=self.rng)
            self.key,self.last=key,frame
        return ACTIONS[self.action]


# --- 5. Rollouts and promotion gates (rl/evaluation.py) ---
# Check movement, repetition and conflict clearance alongside survival.

from dataclasses import asdict
from math import cos, hypot, sin, sqrt, tau
from collections import Counter, deque
from copy import copy

from statistics import mean, median, quantiles


def detour_frame(episode):
    """Return the first verified traversal of a different paved road after seeing the blocker."""
    if not episode['parked']:
        return None
    car = episode['parked'][0]
    c,s = cos(car['a']),sin(car['a'])
    base = episode['frames'][0]
    if hypot(base[0]-car['x'],base[1]-car['y'])>144:
        return None
    city = geometry(episode['spawn']['seed'])[0].city
    xs,ys = city['x_streets'],city['y_streets']
    street = None
    start = None
    ticks = 0
    for i in range(6,len(episode['frames']),6):
        x,y,a,vx,vy,_,hit,onroad = episode['frames'][i]
        dx,dy = x-car['x'],y-car['y']
        cross = abs(-dx*s+dy*c)
        sx,sy = min(xs,key=lambda z:abs(x-z)),min(ys,key=lambda z:abs(y-z))
        ex,ey = abs(x-sx),abs(y-sy)
        line = ('vertical',sx) if ex<ey else ('horizontal',sy)
        # Require sustained forward motion along the road outside intersections.
        aligned = abs(vy)>abs(vx)*1.5 if line[0]=='vertical' else abs(vx)>abs(vy)*1.5
        eligible = (not hit and onroad and cross>58 and max(ex,ey)>45 and min(ex,ey)<=44 and aligned
                    and vx*cos(a)+vy*sin(a)>=10 and hypot(x-base[0],y-base[1])>=70)
        if not eligible:
            street, start, ticks = None, None, 0
            continue
        if street != line:
            street,start,ticks = line,(x,y),0
        ticks += 1
        if ticks>=10 and hypot(x-start[0],y-start[1])>=50:
            return i
    return None


def late_revisit_fraction(frames):
    """Share of latter-half samples within 40 units of a point at least 8 seconds old."""
    points=[f[:2] for f in frames[::30]]
    late=range(len(points)//2,len(points))
    return mean(any((x-a)**2+(y-b)**2<=40**2 for a,b in points[:max(0,i-16)])
                for i,(x,y) in ((i,points[i]) for i in late))


def classify_avoidance(encounters, frames, city):
    """Recognize a detour when recovery continues along a distinct paved street."""
    xs,ys=city['x_streets'],city['y_streets']

    def road(frame):
        x,y,_,vx,vy,_,hit,paved=frame
        if hit or not paved:
            return None
        sx,sy=min(xs,key=lambda s:abs(s-x)),min(ys,key=lambda s:abs(s-y))
        dx,dy=abs(sx-x),abs(sy-y)
        if dx<=44<dy and abs(vy)>1.5*abs(vx) and abs(vy)>=5.:
            return ('vertical',sx)
        if dy<=44<dx and abs(vx)>1.5*abs(vy) and abs(vx)>=5.:
            return ('horizontal',sy)
        return None

    detours=0
    for event in encounters:
        if event['result']!='avoided':
            continue
        start,end=event['start'],event['end']
        before=road(frames[start])
        after=road(frames[end])
        sustained=end+60<len(frames) and all(road(frames[i])==after for i in range(end,end+61,6))
        detour=before is not None and after is not None and before!=after and sustained
        event['maneuver']='detour' if detour else 'cleared conflict'
        detours+=detour
    return detours


def traffic_maneuvers(decisions,frames,snapshots,encounters):
    """Describe verified maneuver subtypes without changing the promotion gates."""
    traffic={frame:{key:(x,y,a) for key,x,y,a in cars} for frame,cars in snapshots}
    overtakes=braking=0
    for event in encounters:
        if event['result']!='avoided':
            continue
        start,end=event['start'],event['end']
        before=traffic.get(start,{}).get(event['vehicle'])
        after=traffic.get(end,{}).get(event['vehicle'])
        if before and after and event.get('maneuver')!='detour':
            direction=before[2]
            first,last=frames[start],frames[end]
            c,s=cos(direction),sin(direction)
            gap_before=(first[0]-before[0])*c+(first[1]-before[1])*s
            gap_after=(last[0]-after[0])*c+(last[1]-after[1])*s
            if (cos(first[2]-direction)>.65 and cos(last[2]-direction)>.65
                    and gap_before<-24. and gap_after>24.
                    and all(f[7] and not f[6] for f in frames[start:end+1:6])):
                event['maneuver']='overtake'
                overtakes+=1
        brake=next((d for d in decisions if start<=d['frame']<end and ACTIONS[d['action']].brake_reverse),None)
        if brake:
            resume=next((d for d in decisions if brake['end']<=d['frame']<end and ACTIONS[d['action']].accelerate),None)
            if resume and end-resume['frame']>=30:
                following=frames[resume['frame']:end+1]
                moved=mean(f[3]*cos(f[2])+f[4]*sin(f[2])>=8. for f in following)
                if all(f[7] for f in following) and moved>=.75:
                    event['braked_and_resumed']=True
                    braking+=1
    return dict(moving_overtakes=overtakes,brake_recoveries=braking)


def parked_contact_time(frame,car):
    """Constant-velocity risk against the obstacle box expanded by the ego radius."""
    x,y,_,vx,vy=frame[:5]
    c,s=cos(car.a),sin(car.a)
    dx,dy=x-car.x,y-car.y
    entered,exited=0.,float('inf')
    for position,velocity,extent in ((dx*c+dy*s,vx*c+vy*s,LENGTH/2+12.),
                                     (-dx*s+dy*c,-vx*s+vy*c,WIDTH/2+12.)):
        if abs(velocity)<1e-8:
            if abs(position)>extent:
                return None
            continue
        t1,t2=sorted(((-extent-position)/velocity,(extent-position)/velocity))
        entered=max(entered,t1)
        exited=min(exited,t2)
        if entered>exited:
            return None
    return entered if 0.<entered<=3. else None


def parked_pass(frames,event,car):
    """Confirm a forward crossing of the car plane and two more seconds of paved driving."""
    start=event['start']
    c,s=cos(car.a),sin(car.a)
    x,y,_,vx,vy=frames[start][:5]
    sign=1. if vx*c+vy*s>0 else -1.
    def coordinates(f):
        return ((f[0]-car.x)*c+(f[1]-car.y)*s)*sign,-(f[0]-car.x)*s+(f[1]-car.y)*c
    if coordinates(frames[start])[0]>-22. or abs(vx*c+vy*s)<5.:
        return False
    for i in range(start+6,min(event.get('end',len(frames)-1)+1,len(frames)-120),6):
        along,lateral=coordinates(frames[i])
        if along<28. or abs(lateral)>55.:
            continue
        if any(f[6] or not f[7] or abs(coordinates(f)[1])>55. for f in frames[start:i+1:6]):
            return False
        following=frames[i+1:i+121]
        return (all(not f[6] and f[7] and (f[3]*c+f[4]*s)*sign>=2. for f in following)
                and coordinates(following[-1])[0]>=along+12.)
    return False


def parked_diagnostics(decisions,frames,parked,events):
    """Attach viewer-only risk estimates and summarize observed changes in controls."""
    if not parked:
        return dict(genuine_passes=0,reaction_count=0,visible_encounters=0,risk_encounters=0)
    observations={i:[] for i in range(len(parked))}
    for row in decisions:
        index=row['frame']
        frame=frames[index]
        cars=sorted((d2,i) for i,car in enumerate(parked)
                    if (d2:=(car.x-frame[0])**2+(car.y-frame[1])**2)<=RANGE**2)[:2]
        threats=[]
        for slot,(d2,i) in enumerate(cars):
            ttc=parked_contact_time(frame,parked[i])
            distance=d2**.5
            observations[i].append((index,distance,ttc,row['action'],slot))
            if ttc is not None:
                threats.append((ttc,distance,slot))
        if threats:
            ttc,distance,slot=min(threats)
            row['obstacle_risk']=dict(ttc=ttc,distance=distance,slot=slot,speed=hypot(*frame[3:5]))
    responses=[]
    detected=risks=passes=0
    for event in events:
        kind,_,identifier=event['vehicle'].partition('_')
        if kind!='parked':
            continue
        i=int(identifier)
        samples=[item for item in observations[i] if event['start']-240<=item[0]<=event.get('end',len(frames)-1)]
        if not samples:
            continue
        first=samples[0]
        detected+=1
        event.update(detection_frame=first[0],detection_distance=first[1],detection_speed=hypot(*frames[first[0]][3:5]),
                     slot_swaps=sum(a[4]!=b[4] for a,b in zip(samples,samples[1:])))
        threat=next((n for n,item in enumerate(samples) if item[2] is not None),None)
        if threat is not None:
            risks+=1
            origin=samples[threat]
            event.update(threat_frame=origin[0],estimated_ttc=origin[2])
            end=event.get('end',len(frames)-1)
            for previous,current in zip(samples[max(0,threat-1):],samples[max(1,threat):]):
                if current[0]>end or current[2] is None:
                    break
                old,new=ACTIONS[previous[3]],ACTIONS[current[3]]
                if (new.brake_reverse and not old.brake_reverse) or new.steering!=old.steering:
                    elapsed=(current[0]-origin[0])/60.
                    event.update(response_frame=current[0],response_distance=current[1],
                                 response_ttc=current[2],response_delay=elapsed)
                    responses.append((current[1],elapsed,current[2]))
                    break
        if event['result']=='avoided' and parked_pass(frames,event,parked[i]):
            event['genuine_pass']=True
            passes+=1
    return dict(genuine_passes=passes,reaction_count=len(responses),visible_encounters=detected,risk_encounters=risks,
                parked_maneuvers=[{'genuine_pass':e.get('genuine_pass',False),'maneuver':e.get('maneuver')}
                                  for e in events if e['result']=='avoided' and e['vehicle'].startswith('parked_')],
                reaction_distance=median(x[0] for x in responses) if responses else None,
                reaction_delay=median(x[1] for x in responses) if responses else None,
                reaction_ttc=median(x[2] for x in responses) if responses else None)


def rollout(env, scenario, policy, *, limit=None, collect=None, gamma=.99):
    observation=env.reset(scenario)
    car=env.world.car
    frames=[]
    decisions=[]
    totals={}
    traffic=[]
    episode_return=discounted_return=0.

    def capture(hit=False,paved=True):
        frames.append([car['x'],car['y'],car['a'],car['vx'],car['vy'],car['steer'],int(hit),int(paved)])

    def capture_traffic():
        if env.world.traffic_on:
            traffic.append([env.world.frame,[[key,round(x,3),round(y,3),round(a,5)]
                                            for key,x,y,a,_,_ in active_vehicles(env.world)]])

    capture()
    capture_traffic()
    while True:
        closing=env.encounters.closing
        focused=env.conflict.engaged(car) if env.conflict else False
        phase=env.conflict.phase if env.conflict else None
        action,diagnostics=policy(observation)
        start=env.world.frame
        parts={}
        event=None
        for _ in range(env.settings['action_repeat']):
            reward,terminated,truncated,info=env.step_frame(action)
            capture(info['collision'],info['onroad'])
            if info['pass_confirmed']:
                event='pass'
            if info.get('conflict_resolution'):
                event=info['conflict_resolution']
            if info.get('task_timeout'):
                event='task_timeout'
            if info['collision']:
                event='collision'
            for key,value in reward.items():
                parts[key]=parts.get(key,0.)+value
                totals[key]=totals.get(key,0.)+value
            if terminated or truncated:
                break
        value=sum(parts.values())
        episode_return+=value
        discounted_return+=gamma**len(decisions)*value
        following=env.observe()
        budget_cut=limit is not None and len(decisions)+1>=limit and not (terminated or truncated)
        row=dict(frame=start,end=env.world.frame,observation=observation,action=action,**diagnostics,
                 closing_conflict=closing,focused_engagement=focused,focus_phase=phase,
                 terminated=terminated,truncated=truncated or budget_cut,event=event,
                 reward=value,components=parts,cumulative=episode_return,survival=env.world.time,
                 distance=env.distance,stationary=env.stationary/60.)
        decisions.append(row)
        capture_traffic()
        if collect is not None:
            collect(row,following)
        if terminated or truncated or budget_cut:
            break
        observation=following
    outcome=('collision' if info['collision'] else 'task_timeout' if info.get('task_timeout') else
             'success' if terminated else 'timeout' if truncated else 'budget_cutoff')
    events=env.detector.events()
    n=env.world.frame
    resolution=info.get('conflict_resolution')
    if resolution=='pass':
        events['pass_confirmed_frame']=n
    late=frames[1+n//2:]
    delta_x=max(f[0] for f in late)-min(f[0] for f in late)
    delta_y=max(f[1] for f in late)-min(f[1] for f in late)
    late_move=mean(hypot(f[3],f[4])>=5. for f in late)
    stopped=env.longest_stationary/60.
    parking=env.stationary>=240 and (env.distance>=25 or env.conflict is not None) and outcome in ('timeout','task_timeout')
    local=hypot(delta_x,delta_y)<40 and len(late)>=1200
    passed=events['pass_confirmed_frame'] is not None
    cars=[asdict(o) for o in scenario.parked]
    alternate=detour_frame(dict(parked=cars,spawn=asdict(scenario.spawn),frames=frames))
    if resolution=='detour' and alternate is None:
        alternate=n
    circle=abs(env.rotation)>=2*tau
    repetitive=sum(max(0,v-90) for v in env.visits.values())/n>.2
    compact=(env.moving>600 and hypot(max(f[0] for f in frames)-min(f[0] for f in frames),
                                     max(f[1] for f in frames)-min(f[1] for f in frames))<150.)
    sustained=(outcome=='timeout' and stopped<=10 and not (parking or local or compact or circle)
               and late_move>=.70 and env.moving/n>=.75)
    active_pass=passed and (outcome=='success' or sustained)
    active_detour=resolution=='detour' or (not passed and sustained and alternate is not None)
    if not scenario.parked:
        behavior='clear'
    elif outcome=='collision':
        behavior='collision'
    elif budget_cut:
        behavior='cutoff'
    elif active_pass:
        behavior='active_pass'
    elif active_detour:
        behavior='active_detour'
    elif stopped>10 or parking:
        behavior='passive'
    elif local or compact or circle:
        behavior='local'
    else:
        behavior='other_survival'
    summary=dict(outcome=outcome,collision=info['collision'],seconds=n/60.,frames=n,decisions=len(decisions),
                 distance=env.distance,moving_fraction=env.moving/n,latter_moving=late_move,
                 stationary_seconds=stopped,parking=parking,stationary=env.moving/n<.10,
                 late_creep=local,repetitive=repetitive,compact_repetition=compact,behavior=behavior,
                 circle=circle,offroad=env.offroad/n,
                 reverse_fraction=mean(f[3]*cos(f[2])+f[4]*sin(f[2]) < -5 for f in frames[1:]),
                 obstacle_group=scenario.group,parked_count=len(scenario.parked),obstacle_side=scenario.side,
                 passed=passed,successful_pass=passed,passes=int(passed),encounters=int(events['encounter_frame'] is not None),
                 detours=int(alternate is not None),alternate_road_frame=alternate,
                 active_detour=active_detour,failed_pass=events['encounter_frame'] is not None and not passed and outcome!='budget_cutoff',
                 active_pass=active_pass,
                 collision_kind='+'.join(sorted(env.world.hit_types)) if info['collision'] else None,
                 minimum_vehicle_clearance=env.minimum_vehicle_clearance,intersections=env.intersections,
                 components=totals,discounted_return=discounted_return,**events)
    summary['closing_decisions']=sum(row['closing_conflict'] for row in decisions)
    summary['return']=episode_return
    if env.schema['version'] in (TRAFFIC_SCHEMA,FOCUS_SCHEMA) or env.conflict:
        paved=[f for f in frames[1:] if f[7]]
        encounters=env.encounters.events
        summary.update(coverage=len(env.visits),
                       latter_extent=hypot(delta_x,delta_y),
                       late_revisit_fraction=late_revisit_fraction(frames),
                       interior_fraction=sum(not boundary(env.world.city,f[0],f[1]) for f in paved)/max(1,len(paved)),
                       traffic_encounters=len(encounters),
                       traffic_avoided=sum(e['result']=='avoided' for e in encounters),
                       traffic_detours=classify_avoidance(encounters,frames,env.world.city),
                       action_counts=dict(Counter(row['action'] for row in decisions)))
        summary.update(parked_diagnostics(decisions,frames,scenario.parked,encounters))
        if encounters:
            summary.update(traffic_maneuvers(decisions,frames,traffic,encounters))
    if env.conflict:
        resolution=env.conflict.success
        summary.update(conflict_resolution=resolution,focus_decisions=sum(r['focused_engagement'] for r in decisions),
                       genuine_passes=int(resolution=='pass'),traffic_detours=int(resolution=='detour'))
    return dict(spawn=asdict(scenario.spawn),parked=cars,
                approach=asdict(scenario),frames=frames,decisions=decisions,summary=summary,
                **({'traffic':traffic,'encounter_events':env.encounters.events} if
                   env.schema['version'] in (TRAFFIC_SCHEMA,FOCUS_SCHEMA) or env.conflict else {}))


def assess_focus(rows,criteria):
    m=summarize(rows)
    n=sum(r['decisions'] for r in rows)
    m.update(success_rate=mean(r['outcome']=='success' for r in rows),
             timeout_rate=mean(r['outcome']=='task_timeout' for r in rows),
             pass_count=sum(r['conflict_resolution']=='pass' for r in rows),
             detour_count=sum(r['conflict_resolution']=='detour' for r in rows),
             brake_recoveries=sum(r.get('brake_recoveries',0) for r in rows),
             local_rate=mean(r['repetitive'] or (r['outcome']=='task_timeout' and r['latter_extent']<18.)
                             for r in rows),
             closing_decision_fraction=sum(r['closing_decisions'] for r in rows)/n,
             focus_decision_fraction=sum(r['focus_decisions'] for r in rows)/n,
             with_encounter=mean(r['traffic_encounters']>0 for r in rows),
             side_success={str(side):mean(r['outcome']=='success' for r in rows if r['obstacle_side']==side)
                           for side in (-1,1) if any(r['obstacle_side']==side for r in rows)})
    gates=dict(success=m['success_rate']>=criteria['success'],collisions=m['collision_rate']<=criteria['collision_max'],
               both_sides=len(m['side_success'])==2 and min(m['side_success'].values())>=criteria['side_success'])
    return dict(summary=m,gates=gates,cases=rows)


def summarize(rows):
    if not rows:
        return {}
    return dict(episodes=len(rows),survival_rate=mean(r['outcome']=='timeout' for r in rows),
                collision_rate=mean(r['collision'] for r in rows),mean_survival=mean(r['seconds'] for r in rows),
                median_moving=median(r['moving_fraction'] for r in rows),median_latter_moving=median(r['latter_moving'] for r in rows),
                median_distance=median(r['distance'] for r in rows),mean_return=mean(r['return'] for r in rows),
                late_creep_rate=mean(r['late_creep'] for r in rows),parking_rate=mean(r['parking'] for r in rows),
                offroad=mean(r['offroad'] for r in rows),passes=sum(r['passed'] for r in rows),
                encounters=sum(r['encounters'] for r in rows),active_pass_rate=mean(r['active_pass'] for r in rows),
                active_avoidance_rate=mean(r['active_pass'] or r['active_detour'] for r in rows),
                behavior_counts=dict(Counter(r['behavior'] for r in rows)))


def survival_gates(rows):
    """Activity checks from the renewable-reward survival experiment."""
    m=summarize(rows)
    return dict(survival=m['survival_rate']>=.90,moving=m['median_moving']>=.75,
                latter_moving=m['median_latter_moving']>=.70,
                consistent_moving=mean(r['latter_moving']>=.5 for r in rows)>=.80,
                stops=(quantiles([r['stationary_seconds'] for r in rows],n=10,method='inclusive')[-1]
                       if len(rows)>1 else rows[0]['stationary_seconds'])<=10.,
                parking=m['parking_rate']<=.10,local=m['late_creep_rate']<=.10)


def assess(rows):
    clear=[r for r in rows if not r['parked_count']]
    blocked=[r for r in rows if r['parked_count']]
    result=dict(summary=summarize(rows),clear=summarize(clear),cases=rows,gates=survival_gates(clear) if clear else {})
    if blocked:
        b=summarize(blocked)
        sides={str(side):summarize([r for r in blocked if r['obstacle_side']==side]) for side in (-1,1)}
        b.update(pass_given_encounter=b['passes']/max(1,b['encounters']),
                 encounter_rate=b['encounters']/len(blocked),vehicle_collisions=sum('vehicle' in (r['collision_kind'] or '') for r in blocked))
        result.update(blocked=b,sides=sides)
        result['gates'].update(pass_rate=b['pass_given_encounter']>=.60,engagement=b['encounter_rate']>=.75,
            collisions=b['collision_rate']<=.10,active_avoidance=b['active_avoidance_rate']>=.60,
            passive_limit=b['behavior_counts'].get('passive',0)/len(blocked)<=.10,
            local_limit=b['behavior_counts'].get('local',0)/len(blocked)<=.10,
            sides=all(s and s['passes']/s['episodes']>=.50 for s in sides.values()))
    return result


def assess_survival(rows, mode, criteria):
    m=summarize(rows)
    encounters=sum(r['traffic_encounters'] for r in rows)
    m.update(collision_types=dict(Counter(r['collision_kind'] for r in rows if r['collision'])),
             stop_p90_seconds=quantiles([r['stationary_seconds'] for r in rows],n=10,method='inclusive')[-1]
             if len(rows)>1 else rows[0]['stationary_seconds'],
             consistent_moving=mean(r['latter_moving']>=.50 for r in rows),
             local_rate=mean(r['late_creep'] or r['compact_repetition'] or
                             r.get('late_revisit_fraction',float(r['repetitive']))>=.55 for r in rows),
             median_late_revisit=median(r.get('late_revisit_fraction',float(r['repetitive'])) for r in rows),
             median_coverage=median(r['coverage'] for r in rows),
             interior_fraction=mean(r['interior_fraction'] for r in rows),
             reverse_fraction=mean(r['reverse_fraction'] for r in rows),
             with_encounter=mean(r['traffic_encounters']>0 for r in rows),
             traffic_encounters=encounters,
             traffic_avoided=sum(r['traffic_avoided'] for r in rows),
             traffic_detours=sum(r.get('traffic_detours',0) for r in rows),
             vehicle_collision_rate=mean('vehicle' in (r['collision_kind'] or '') for r in rows))
    m['avoidance_rate']=m['traffic_avoided']/max(1,encounters)
    m['closing_decision_fraction']=sum(r.get('closing_decisions',0) for r in rows)/max(1,sum(r['decisions'] for r in rows))
    m['genuine_passes']=sum(r.get('genuine_passes',0) for r in rows)
    m['moving_overtakes']=sum(r.get('moving_overtakes',0) for r in rows)
    m['brake_recoveries']=sum(r.get('brake_recoveries',0) for r in rows)
    m['reaction_count']=sum(r.get('reaction_count',0) for r in rows)
    for key in ('reaction_distance','reaction_delay','reaction_ttc'):
        values=[r[key] for r in rows if r.get(key) is not None]
        m[key]=median(values) if values else None
    m['action_counts']=dict(sum((Counter(r['action_counts']) for r in rows),Counter()))
    c=criteria
    gates=dict(survival=m['survival_rate']>=c['survival'],moving=m['median_moving']>=c['moving'],
               latter_moving=m['median_latter_moving']>=c['latter_moving'],
               consistent_moving=m['consistent_moving']>=c['consistent_moving'],
               stops=m['stop_p90_seconds']<=c['stop_p90_seconds'],parking=m['parking_rate']<=c['parking_max'],
               local=m['local_rate']<=c['local_max'],offroad=m['offroad']<=c['offroad_max'],
               reverse=m['reverse_fraction']<=c['reverse_max'],distance=m['median_distance']>=c['distance_min'],
               coverage=m['median_coverage']>=c['coverage_min'],interior=m['interior_fraction']>=c['interior_min'])
    if mode!='clear':
        gates.update(encounters=m['with_encounter']>=c['with_encounter_min'],
                     avoidance=m['avoidance_rate']>=c['avoidance_min'],
                     vehicle_collisions=m['vehicle_collision_rate']<=c['vehicle_collision_max'])
    return dict(summary=m,gates=gates,cases=rows)


def contact_time(features, radius=25.):
    """Estimate first contact with the game's traffic collision radius at constant velocity."""
    _,x,y,vx,vy=features
    separation=x*x+y*y-radius*radius
    if separation<=0:
        return 0.
    speed2=vx*vx+vy*vy
    closing=-(x*vx+y*vy)
    discriminant=closing*closing-speed2*separation
    if closing<=0 or discriminant<0 or speed2==0:
        return None
    return separation/(closing+sqrt(discriminant))


def traffic_maneuver_probe(world, snapshot, repeat):
    """Try bounded, paved counterfactuals from a saved simulator state for diagnosis only."""
    from city import on_city_road
    viable=[]
    for index,command in enumerate(ACTIONS):
        for held in (repeat,4*repeat):
            trial=copy(world)
            car,traffic,camera,frame,time,rng=snapshot
            trial.car=car.copy()
            trial.traffic=[vehicle.copy() for vehicle in traffic]
            trial.camera=camera.copy()
            trial.frame,trial.time,trial.rng_state=frame,time,rng
            trial.particles,trial.skids=[],[]
            trial.hit_types=set()
            trial.traffic_contact=None
            trial.collisions=0
            for offset in range(72):
                trial.step(command if offset<held else ACTIONS[4])
                if trial.collisions or not on_city_road(trial.city,trial.car['x'],trial.car['y']):
                    break
            else:
                viable.append(dict(action=index,held_frames=held,braking=command.brake_reverse,
                                   steering=bool(command.steering)))
    return viable


def audit_moving_collision(env, case, policy, *, gamma=.99):
    """Replay a failed episode and inspect actual contacts and policy input at decision time."""
    history=[]
    repeat=env.settings['action_repeat']
    snapshots=deque(maxlen=1+120//repeat)
    contacts=[]

    def contact(frame,vehicle,distance,blocker):
        if not any(entry['vehicle']==vehicle for entry in contacts):
            contacts.append(dict(frame=frame,vehicle=vehicle,contact_distance=distance,blocked_by_vehicle=blocker))

    def observe_action(observation):
        world=env.world
        world.traffic_contact=contact
        action,diagnostics=policy(observation)
        entries=nearby_vehicles(world.car,active_vehicles(world))
        detected={name:dict(distance=sqrt(distance),relative_position=relative[1:3],
                            relative_velocity=relative[3:5],ttc=contact_time(relative))
                  for distance,name,relative in entries}
        imminent=[(row['ttc'],key) for key,row in detected.items() if row['ttc'] is not None and row['ttc']<=2.]
        ranked=[key for _,key in sorted(imminent)]
        ranked.extend(key for key in detected if key not in ranked)
        history.append(dict(frame=world.frame,ego_speed=hypot(world.car['vx'],world.car['vy']),
                            slots=list(detected)[:2],four_nearest=list(detected)[:4],risk_slots=ranked[:2],vehicles=detected,
                            action=action,probabilities=diagnostics['probabilities']))
        snapshots.append((world.car.copy(),[vehicle.copy() for vehicle in world.traffic],
                          world.camera.copy(),world.frame,world.time,world.rng_state))
        return action,diagnostics

    episode=rollout(env,case,observe_action,gamma=gamma)
    for hit in contacts:
        name=hit['vehicle']
        near=[row for row in history if name in row['vehicles']]
        visible=[row for row in near if name in row['slots']]
        recent_risk=[row for row in near if row['frame']>=hit['frame']-120
                     and row['vehicles'][name]['ttc'] is not None and row['vehicles'][name]['ttc']<=2.]

        def details(row):
            return ({k:v for k,v in row.items() if k!='vehicles'}|{'target':row['vehicles'].get(name)}) if row else None

        consecutive=0
        for row in reversed(history):
            if name not in row['slots']:
                break
            consecutive+=1
        checkpoint_frames={snapshots[-1][3],snapshots[max(0,len(snapshots)-1-30//repeat)][3]}
        if recent_risk:
            checkpoint_frames.add(recent_risk[0]['frame'])
        probes=[]
        for snapshot in snapshots:
            frame=snapshot[3]
            if frame not in checkpoint_frames:
                continue
            choices=traffic_maneuver_probe(env.world,snapshot,repeat)
            probes.append(dict(frame=frame,time_to_actual_contact=(hit['frame']-frame)/60.,
                               target_in_slots=name in history[frame//repeat]['slots'],
                               braking_feasible=any(choice['braking'] for choice in choices),
                               steering_feasible=any(choice['steering'] for choice in choices),choices=choices))
        hit.update(ever_visible=bool(visible),visible_on_last_decision=bool(consecutive),
                   continuously_visible_seconds=(((consecutive-1)*repeat+hit['frame']-history[-1]['frame'])/60.
                                                 if consecutive else 0.),
                   range_entry=details(near[0] if near else None),first_visible=details(visible[0] if visible else None),
                   last_visible=details(visible[-1] if visible else None),
                   first_predicted_contact=details(recent_risk[0] if recent_risk else None),
                   last_decision=details(history[-1]),
                   obscured_risk_samples=[details(row) for row in recent_risk if name not in row['slots']],
                   slot_displacements=[details(row) for previous,row in zip(history,history[1:])
                                       if row['frame']>=hit['frame']-120 and name in previous['slots']
                                       and name in row['vehicles'] and name not in row['slots']],
                   probes=probes)
    return episode,contacts


# --- 6. Recovery scenarios and rewards (rl/behavior.py) ---
# Offline probes certify starts. Success requires sustained contact-free forward travel.

from collections import Counter
from itertools import groupby
from statistics import mean
from math import atan2, cos, hypot, pi, sin

from city import on_city_road
from simulation import CELL, LIMIT, World

FPS=60
MOTION_SPEED=5.
ESCAPE_DISTANCE=25.


def longitudinal(frame):
    """Velocity along the car's current heading in world units per second."""
    return frame[3]*cos(frame[2])+frame[4]*sin(frame[2])


def obstruction(episode, index, world, traffic):
    """Identify solid footprints ahead of the stationary car's swept path."""
    x,y,a=episode['frames'][index][:3]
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
    for car in episode.get('parked',()):
        dx,dy=car['x']-x,car['y']-y
        if -8<dx*c+dy*s<45 and abs(-dx*s+dy*c)<24:
            found.append('stationary vehicle')
    if traffic:
        current,previous=traffic
        old={key:(vx,vy) for key,vx,vy,_ in previous[1]}
        for key,vx,vy,_ in current[1]:
            dx,dy=vx-x,vy-y
            if -8<dx*c+dy*s<45 and abs(-dx*s+dy*c)<24:
                ox,oy=old.get(key,(vx,vy))
                found.append('moving vehicle' if hypot(vx-ox,vy-oy)>.5 else 'stationary vehicle')
    if len(found)>1:
        return 'multiple surrounding obstacles'
    return found[0] if found else None


def analyze_motion(episode, *, seconds=1., initial_obstruction=None, detector='progress'):
    """Measure runs of reverse motion and sustained acceleration without progress."""
    frames=episode['frames']
    decisions=episode['decisions']
    n=len(frames)-1
    if not n:
        raise ValueError('motion analysis needs at least one physics frame')
    speed=[hypot(frame[3],frame[4]) for frame in frames]
    along=[longitudinal(frame) for frame in frames]
    actions=[None]*(n+1)
    for row in decisions:
        actions[row['frame']+1:row['end']+1]=[row['action']]*(row['end']-row['frame'])
    hits=[i for i,frame in enumerate(frames) if i and frame[6]]
    hit_set=set(hits)
    world=geometry(episode['spawn']['seed'])[0]
    snapshots=episode.get('traffic',())
    by_frame={row[0]:i for i,row in enumerate(snapshots)}

    def nearby(i):
        j=by_frame.get(i)
        if j is None and snapshots:
            j=next((by_frame[k] for k in range(i-1,max(-1,i-8),-1) if k in by_frame),None)
        traffic=(snapshots[j],snapshots[max(0,j-1)]) if j is not None else ()
        return obstruction(episode,i,world,traffic)

    reverse=[]
    i=1
    while i<=n:
        if along[i]>=-MOTION_SPEED:
            i+=1
            continue
        start=i
        distance=0.
        while i<=n and along[i]<-MOTION_SPEED:
            a=frames[i][2]
            dx,dy=frames[i][0]-frames[i-1][0],frames[i][1]-frames[i-1][1]
            distance+=max(0.,-(dx*cos(a)+dy*sin(a)))
            i+=1
        end=i-1
        clearances=[e['vehicle'] for e in episode.get('encounter_events',())
                    if e['result']=='avoided' and e['start']<=end and e.get('end',n)>=start]
        reverse.append(dict(start=start,end=end,duration=(end-start+1)/FPS,distance=distance,
                            avoided_vehicles=clearances,collision_during=any(start<=h<=end for h in hits),
                            collision_within_second=any(start<=h<=end+FPS for h in hits),
                            brake_commanded=any(action is not None and ACTIONS[action].brake_reverse
                                                for action in actions[max(1,start-12):end+1]),
                            near_obstacle=bool(nearby(start) or nearby(end)),
                            repetitive=bool(reverse and start-reverse[-1]['end']<=3*FPS)))

    def event(start,trigger,cause):
        return dict(start=start,trigger=trigger,cause=cause,end=None,forward_resumed=False)

    stuck=[]
    low_since=0
    forward_since=None
    window=round(seconds*FPS)
    pending=event(0,0,initial_obstruction) if initial_obstruction else None
    if pending:
        stuck.append(pending)

    def blocked_at(i):
        if detector=='strict':
            if i-low_since<window:
                return None
            length=window
        else:
            if i%6 or i<window//2:
                return None
            half=window//2
            recent_hits=sum(k in hit_set for k in range(i-half+1,i+1))
            length=half if recent_hits>=8 else window
            if i<length:
                return None
        begin=i-length
        dx,dy=frames[i][0]-frames[begin][0],frames[i][1]-frames[begin][1]
        displacement=hypot(dx,dy)
        throttle=sum(actions[k] is not None and ACTIONS[actions[k]].accelerate for k in range(begin+1,i+1))
        contacts=sum(k in hit_set for k in range(begin+1,i+1))
        if detector=='strict':
            if displacement>=MOTION_SPEED or throttle<length/2:
                return None
        else:
            if displacement>=8. or (contacts<8 and throttle<12):
                return None
            x,y=frames[begin][:2]
            if any(hypot(f[0]-x,f[1]-y)>10. for f in frames[begin+1:i+1]):
                return None
        cause=nearby(i)
        if detector!='strict' and cause in ('moving vehicle','stationary vehicle') and contacts<8:
            # A brief approach followed by a brake can be a normal yield.
            if throttle<24 or not any(u < -MOTION_SPEED for u in along[begin+1:i+1]):
                return None
        if not (cause or contacts):
            return None
        found=event(begin,i,cause or 'other causes')
        found['trigger_evidence']=dict(seconds=length/FPS,peak_speed=max(speed[begin+1:i+1]),
                                        displacement=displacement,acceleration_fraction=throttle/length,
                                        contact_frames=contacts)
        return found

    for i in range(1,n+1):
        if along[i]>=MOTION_SPEED:
            if forward_since is None:
                forward_since=i
        else:
            forward_since=None
        if speed[i]>=MOTION_SPEED:
            low_since=i
        if pending:
            travel=hypot(frames[i][0]-frames[pending['start']][0],frames[i][1]-frames[pending['start']][1])
            if (forward_since is not None and i-max(forward_since,pending['trigger']+1)+1>=FPS
                    and travel>=ESCAPE_DISTANCE and not any(k in hit_set for k in range(i-FPS+1,i+1))):
                pending.update(end=i,forward_resumed=True)
                pending=None
                low_since=i
        elif (pending:=blocked_at(i)) is not None:
            stuck.append(pending)
    for i,item in enumerate(stuck):
        start,end=item['start'],item['end'] or n
        item.update(duration=(end-item['trigger'])/FPS,additional_contact_frames=sum(item['trigger']<h<=end for h in hits),
                    reversing_used=any(r['start']<=end and r['end']>item['trigger'] for r in reverse),
                    action_counts=dict(Counter(str(d['action']) for d in decisions if d['frame']<end and d['end']>start)),
                    became_stuck_again=i+1<len(stuck) and item['forward_resumed'],
                    censored_by_contact=not item['forward_resumed'] and bool(hits and hits[-1]==n
                                                 and episode['summary']['outcome']=='collision'))

    for row in reverse:
        row['recovery_overlap']=any(row['start']<=(e['end'] or n) and row['end']>=e['trigger'] for e in stuck)
        row['unexplained']=not (row['near_obstacle'] or row['avoided_vehicles'] or row['recovery_overlap'])
    ordinary_stops=obstruction_unverified=0
    accel=[0]
    for action in actions[1:]:
        accel.append(accel[-1]+int(action is not None and ACTIONS[action].accelerate))
    for slow,group in groupby(range(1,n+1),key=lambda i:speed[i]<MOTION_SPEED):
        if not slow:
            continue
        indices=list(group)
        start,end=indices[0],indices[-1]
        if len(indices)<window or any(start<=(event['end'] or n) and end>=event['start'] for event in stuck):
            continue
        if max(accel[i]-accel[i-window] for i in range(start+window-1,end+1))<window/2:
            ordinary_stops+=1
        else:
            obstruction_unverified+=1
    reversed_seconds=sum(r['duration'] for r in reverse)
    totals=dict(brake_reverse_actions=sum(ACTIONS[d['action']].brake_reverse for d in decisions),
                reverse_maneuvers=len(reverse),reverse_seconds=reversed_seconds,
                max_reverse_seconds=max((r['duration'] for r in reverse),default=0.),
                reverse_distance=sum(r['distance'] for r in reverse),reverse_fraction=reversed_seconds/(n/FPS),
                reverse_avoidance_maneuvers=sum(bool(r['avoided_vehicles']) for r in reverse),
                reverse_contacts=sum(r['collision_within_second'] for r in reverse),
                reverse_direct_contacts=sum(r['collision_during'] for r in reverse),
                reverse_with_brake_command=sum(r['brake_commanded'] for r in reverse),
                reverse_unexplained=sum(r['unexplained'] for r in reverse),
                reverse_repetitive=sum(r['repetitive'] for r in reverse),
                stuck_events=len(stuck),stuck_recovered=sum(e['forward_resumed'] for e in stuck),
                stuck_censored=sum(e['censored_by_contact'] for e in stuck),
                low_acceleration_stops=ordinary_stops,unverified_slow_acceleration=obstruction_unverified,
                recovery_seconds=[e['duration'] for e in stuck if e['forward_resumed']])
    return dict(totals=totals,reverse=reverse,stuck=stuck)


RECOVERY_CAUSES=('building obstruction','building corner','stationary vehicle','moving vehicle',
                 'multiple surrounding obstacles','map boundary')


def restore_contact(case):
    """Load a genuine post-contact state into the original simulator."""
    world=World(case['seed'])
    world.car.update(case['car'])
    world.camera.update(x=world.car['x'],y=world.car['y'])
    world.traffic=[t.copy() for t in case['traffic']]
    world.rng_state=case['rng_state']
    return world


def contact_start(seed, cause, rng, *, near_stuck=False):
    world=World(seed)
    heading=rng.uniform(-pi,pi)
    speed=rng.uniform(4.,10.)
    prelude=1
    target=None
    if cause.startswith('building'):
        b=rng.choice(world.buildings)
        left,top=b['x'],b['y']
        right,bottom=left+b['length'],top+b['width']
        dx,dy=rng.choice((-1,1)),rng.choice((-1,1))
        if cause=='building corner':
            x,y=(right if dx>0 else left),(bottom if dy>0 else top)
            a=atan2(dy,dx)+rng.uniform(-.18,.18)
        elif rng.random()<.5:
            x,y=(right if dx>0 else left),rng.uniform(top+.25*b['width'],bottom-.25*b['width'])
            a=0. if dx>0 else pi
        else:
            x,y=rng.uniform(left+.25*b['length'],right-.25*b['length']),(bottom if dy>0 else top)
            a=pi/2 if dy>0 else -pi/2
        offset=rng.uniform(12.3,17.)
        x,y=x+cos(a)*offset,y+sin(a)*offset
        heading=a+pi+rng.uniform(-.27,.27)
    elif cause=='map boundary':
        a=rng.randrange(4)*pi/2
        reach=LIMIT+34-rng.uniform(.4,5.)
        across=rng.choice(world.city['x_streets'])+rng.uniform(-28,28)
        x,y=reach*cos(a)-across*sin(a),reach*sin(a)+across*cos(a)
        heading=a+rng.uniform(-.38,.38)
    else:
        target=world.traffic[0]
        target.update(axis=rng.randrange(2),dir=rng.choice((-1,1)),lane=rng.choice((-CELL,0,CELL)),
                      pos=rng.uniform(-1040,1040),blocked=False)
        pose=world.traffic_pose(target)
        c,s=cos(pose['a']),sin(pose['a'])
        if cause=='moving vehicle':
            along=rng.uniform(5.,15.)
            lateral=rng.choice((-1,1))*rng.uniform(24.15,24.65)
            prelude=4
            speed=0.
        else:
            along=rng.uniform(25.4,29.)
            lateral=rng.uniform(-5.,5.)
            heading=pose['a']+pi+rng.uniform(-.20,.20)
        x,y=pose['x']+along*c-lateral*s,pose['y']+along*s+lateral*c
        if cause=='multiple surrounding obstacles':
            world.traffic[1].update(axis=target['axis'],dir=target['dir'],lane=target['lane'],
                                    pos=target['pos']+target['dir']*(along+rng.uniform(29.,39.)),blocked=False)
    if world.collision(x,y):
        return None
    world.car.update(x=x,y=y,a=heading,vx=speed*cos(heading),vy=speed*sin(heading))
    if near_stuck:
        nearby=dict(car=dict(world.car,vx=world.car['vx']*.35,vy=world.car['vy']*.35),
                    traffic=[t.copy() for t in world.traffic],rng_state=world.rng_state)
    known=[]
    world.traffic_contact=lambda frame,key,distance,blocker:known.append(key)
    for _ in range(90):
        world.step(ACTIONS[prelude])
        if not world.collisions:
            continue
        if target:
            moving=cause=='moving vehicle'
            if target['id'] not in known or moving==target['blocked']:
                return None
        elif known:
            return None
        case=dict(seed=seed,cause=cause,car=world.car.copy(),traffic=[t.copy() for t in world.traffic],
                    rng_state=world.rng_state,approach=dict(x=x,y=y,heading=heading,speed=speed,
                      frames=world.frame,action=prelude,contacted_vehicles=known,contact_count=world.collisions,
                      target_blocked_at_contact=target['blocked'] if target else None))
        if near_stuck:
            case.update(nearby)
        return dict(case,start_kind='near obstruction' if near_stuck else 'post-contact')
    return None


def recovery_witness(case, sequence):
    """Test a short open-loop sequence offline, retaining no actions for the policy."""
    world=restore_contact(case)
    start=world.car.copy()
    consecutive=0
    reverse_used=False
    contact_free=0
    for action,duration in sequence:
        for _ in range(duration):
            previous=world.collisions
            world.step(ACTIONS[action])
            car=world.car
            u=car['vx']*cos(car['a'])+car['vy']*sin(car['a'])
            consecutive=consecutive+1 if u>=MOTION_SPEED else 0
            reverse_used|=u < -MOTION_SPEED
            contact_free=contact_free+1 if previous==world.collisions else 0
            if consecutive>=FPS and contact_free>=FPS and hypot(car['x']-start['x'],car['y']-start['y'])>=ESCAPE_DISTANCE:
                return dict(frames=world.frame,reversing=reverse_used,additional_contacts=world.collisions)
    return None


def recovery_case(seed, cause, rng, *, near_stuck=False):
    case=contact_start(seed,cause,rng,near_stuck=near_stuck)
    if not case:
        return None
    forward=None
    reverse=None
    for steer in rng.sample((1,0,2),3):
        witness=recovery_witness(case,((steer,52),(1,155)))
        if witness and not witness['reversing']:
            forward=dict(initial_action=steer,**witness)
            break
    for back,turn in rng.sample(((6,2),(8,0),(7,0),(7,2),(7,1)),5):
        witness=recovery_witness(case,((back,60),(turn,65),(1,135)))
        if witness and witness['reversing']:
            reverse=dict(initial_action=back,**witness)
            break
    if not (forward or reverse):
        return None
    # Test both probe sequences offline for each accepted state.
    case['witnesses']=dict(forward_only=forward,with_reverse=reverse)
    return case


def certified_cases(cause, seed, excluded, count, *, near_fraction=.25):
    """Build randomized, certified starts without exposing witness actions to the learner."""
    import random
    rng=random.Random(seed)
    cases=[]
    near_count=round(count*near_fraction)
    kinds=[True]*near_count+[False]*(count-near_count)
    rng.shuffle(kinds)
    used=set(excluded)
    for _ in range(count*75):
        city=rng.getrandbits(32)
        if city in used:
            continue
        used.add(city)
        case=recovery_case(city,cause,rng,near_stuck=kinds[len(cases)])
        if case:
            cases.append(case)
            if len(cases)==count:
                return cases
    raise RuntimeError(f'Could not certify {count} recovery starts for {cause}')


def recovery_episode(case, policy, repeat=6, horizon=12*FPS, *, collect=None, limit=None,
                     stop_on_escape=False):
    """Play through contact with the ordinary game engine for a fixed diagnostic window."""
    world=restore_contact(case)
    _,origin,roads,danger=geometry(world.seed)
    episode=dict(spawn=dict(seed=world.seed,x=world.car['x'],y=world.car['y'],angle=world.car['a']),
                 parked=[],traffic=[],frames=[],decisions=[],encounter_events=[])

    def capture(hit):
        p=world.car
        episode['frames'].append([p['x'],p['y'],p['a'],p['vx'],p['vy'],p['steer'],
                                  int(hit),int(on_city_road(world.city,p['x'],p['y']))])

    def traffic_frame():
        episode['traffic'].append([world.frame,[[key,round(x,3),round(y,3),round(a,5)]
                                                for key,x,y,a,_,_ in active_vehicles(world)]])

    capture(False)
    traffic_frame()
    distance=0.
    stopped=0
    origin_car=world.car.copy()
    forward=0
    contact_gap=0 if case.get('start_kind')!='near obstruction' else repeat
    escape_frame=None
    result='timeout'
    cumulative=0.

    def observe():
        return encode_observation(world.car,origin,roads,danger,vehicles=active_vehicles(world))

    obs=observe()
    while world.frame<horizon:
        action,diagnostics=policy(obs)
        start=world.frame
        before=world.collisions
        new_contacts=0
        for _ in range(min(repeat,horizon-start)):
            last=world.collisions
            world.step(ACTIONS[action])
            hit=world.collisions>last
            if hit and contact_gap>=repeat:
                new_contacts+=1
            contact_gap=0 if hit else contact_gap+1
            capture(hit)
            current,previous=episode['frames'][-1],episode['frames'][-2]
            distance+=hypot(current[0]-previous[0],current[1]-previous[1])
            stopped=stopped+1 if hypot(current[3],current[4])<MOTION_SPEED else 0
            forward=forward+1 if not hit and longitudinal(current)>=MOTION_SPEED else 0
            if escape_frame is None and forward>=FPS and hypot(current[0]-origin_car['x'],current[1]-origin_car['y'])>=ESCAPE_DISTANCE:
                escape_frame=world.frame
                if stop_on_escape:
                    break
        first_escape=escape_frame is not None and escape_frame>start
        ended=stop_on_escape and (first_escape or world.frame==horizon)
        budget_cut=limit is not None and len(episode['decisions'])+1>=limit and not ended
        if stop_on_escape:
            components=dict(success=1. if first_escape else 0.,
                            timeout=-1. if world.frame==horizon and not first_escape else 0.,
                            step=-.01 if not ended else 0.,new_contact=-.035*new_contacts)
        else:
            components={}
        reward=sum(components.values())
        cumulative+=reward
        row=dict(frame=start,end=world.frame,observation=obs,action=action,**diagnostics,
                 event='escape' if first_escape else 'contact' if world.collisions>before else None,
                 survival=world.time,distance=distance,stationary=stopped/FPS,reward=reward,
                 cumulative=cumulative,components=components,terminated=ended,
                 truncated=budget_cut or (not stop_on_escape and world.frame==horizon))
        episode['decisions'].append(row)
        traffic_frame()
        following=observe() if collect is not None or not (ended or budget_cut) else None
        if collect is not None:
            collect(row,following)
        if ended or budget_cut:
            result='success' if first_escape else 'budget_cutoff' if budget_cut else 'timeout'
            break
        obs=following
    episode['summary']=dict(outcome=result if stop_on_escape else 'recovery diagnostic',
                            seconds=world.frame/FPS,frames=world.frame,decisions=len(episode['decisions']),return_value=cumulative,
                            collision=bool(world.collisions),
                            collision_kind='post_contact' if world.collisions else None,
                            approach=case['approach'],start_kind=case.get('start_kind','post-contact'),
                            additional_contacts=world.collisions,
                            behavior=case['cause'])
    analysis=analyze_motion(episode,initial_obstruction=case['cause'])
    episode['motion_analysis']=analysis
    primary=analysis['stuck'][0]
    episode['summary'].update(recovered=primary['forward_resumed'],recovery_seconds=primary['duration'],
                              escape_used_reverse=primary['reversing_used'],became_stuck_again=primary['became_stuck_again'],
                              additional_contact_frames=primary['additional_contact_frames'],
                              clean_recovery=primary['forward_resumed'] and not primary['additional_contact_frames'],
                              forward_continuation=bool(primary['end'] is not None and len(episode['frames'])>primary['end']+FPS
                                  and any(all(not f[6] and longitudinal(f)>=MOTION_SPEED
                                              for f in episode['frames'][i:i+FPS])
                                          for i in range(primary['end']+1,min(len(episode['frames'])-FPS+1,primary['end']+2*FPS),repeat))),
                              contact_frames=sum(f[6] for f in episode['frames']),
                              failed_forward_exit=not primary['forward_resumed'] and
                                  max(hypot(f[0]-origin_car['x'],f[1]-origin_car['y']) for f in episode['frames'])>=ESCAPE_DISTANCE,
                              motion_analysis=analysis['totals'],witnesses=case['witnesses'])
    return episode


def recovery_metrics(rows):
    escaped=[row for row in rows if row['recovered']]
    return dict(episodes=len(rows),successes=len(escaped),success_rate=len(escaped)/len(rows),
                clean=sum(row['clean_recovery'] for row in rows),
                strict_clean=sum(row['recovered'] and not row['additional_contacts'] for row in rows),
                timeouts=len(rows)-len(escaped),mean_escape_seconds=mean(row['recovery_seconds'] for row in escaped)
                if escaped else None,contact_frames=sum(row['contact_frames'] for row in rows),
                additional_contacts=sum(row['additional_contacts'] for row in rows),
                contacted=sum(bool(row['additional_contacts']) for row in rows),
                forward_continuation=sum(row['forward_continuation'] for row in rows),
                failed_forward_exits=sum(row['failed_forward_exit'] for row in rows),
                repeated_obstruction=sum(row['became_stuck_again'] for row in rows),
                reverse_maneuvers=sum(row['motion_analysis']['reverse_maneuvers'] for row in rows),
                reverse_seconds=sum(row['motion_analysis']['reverse_seconds'] for row in rows),
                reverse_distance=sum(row['motion_analysis']['reverse_distance'] for row in rows))


# --- 7. Training and checkpoint selection (rl/trainer.py) ---
# Use fixed validation for selection and retention checks for curriculum promotion.

import argparse
import gzip
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from rl.dqn import DQN, Transition

CONFIG=ROOT/'configs/dqn.json'
PPO_CONFIG=ROOT/'configs/ppo.json'
FORMAT='freeway-dqn-run-v2'
PPO_FORMAT='freeway-ppo-run-v1'


def atomic(path, writer):
    path=Path(path)
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        temporary=Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            stream.close()
            os.replace(temporary,path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic(path,lambda f:f.write(json.dumps(data,indent=2,allow_nan=False).encode()))


def write_episode(path, episode):
    atomic(path,lambda f:f.write(gzip.compress(json.dumps(episode,separators=(',',':'),allow_nan=False).encode(),compresslevel=1)))


def load_run_config(path, stage, preset=None):
    data=(json.loads(PPO_CONFIG_JSON) if Path(path)==PPO_CONFIG
          else json.loads(resolve_path(path).read_text()))
    task={**data.get('task_defaults',{}),**data['stages'][str(stage)]}
    if task.get('future'):
        raise ValueError(f'Stage {stage} is reserved for {task["name"]}.')
    if preset:
        entry=data['presets'][preset]
        if entry['stage']!=stage:
            raise ValueError(f'{preset} belongs to Stage {entry["stage"]}')
        task.update(entry['task'])
    if not 0<=task.get('clear_fraction',.25)<=1:
        raise ValueError('clear_fraction must be between zero and one')
    if task['horizon']<1 or task['action_repeat']<1:
        raise ValueError('horizon and action_repeat must be positive')
    result=dict(stage=stage,seed=data['seed'],decisions=data['decisions'],
                validate_every=data['validate_every'],task=task,agent=data['agent'])
    if 'promotion' in data:
        result.update({k:v for k,v in data.items() if k not in {'stages','task_defaults','presets'}})
        result['prior_tasks']=[{**data['task_defaults'],**data['stages'][str(i)]} for i in range(1,stage)]
    if preset:
        result.update(entry.get('run',{}))
    if 'training_mix' in task:
        result['retention_stages']=[1,3]
        result['prior_tasks']=[result['prior_tasks'][i-1] for i in result['retention_stages']]
        result['training_tasks']={stage_task['mode']:stage_task for stage_task in (
            *result['prior_tasks'],{**data['task_defaults'],**data['stages']['2']},task)}
        weights=task['training_mix']
        if set(weights)!=set(result['training_tasks']) or any(type(v) is not int or v<=0 for v in weights.values()):
            raise ValueError('the training mix needs positive integer weights for all four gameplay modes')
        if any(stage_task['reward']!=task['reward'] for stage_task in result['training_tasks'].values()):
            raise ValueError('mixed gameplay uses the same reward across tasks')
    return result


def model_path(value):
    for algorithm in ('ppo','dqn'):
        directory=ROOT/'models'/algorithm
        entry=json.loads((directory/'index.json').read_text()).get(str(value))
        if entry is None:
            continue
        local=directory/entry['file'] if 'file' in entry else None
        if local is not None and local.is_file():
            return local
        if 'archived' in entry:
            return archive_root()/entry['archived']
        if 'source' in entry:
            return resolve_path(ROOT/entry['source'])
    return resolve_path(value)


def checkpoint(path, config, agent, state, rng=None):
    task=config['task']
    ppo='promotion' in config
    payload=dict(format=PPO_FORMAT if ppo else FORMAT,schema=observation_schema(task['schema']),
                 actions=[a.to_dict() for a in ACTIONS], config=config,
                 decisions=agent.decisions,updates=agent.updates,state=state)
    payload.update(agent.weights() if ppo else dict(online=agent.online.state_dict()))
    if rng is not None:
        payload.update(agent.recovery() if ppo else agent.recovery_state(),scenario_rng=rng.getstate())
    atomic(path,lambda f:torch.save(payload,f))


def read_checkpoint(path):
    data=torch.load(model_path(path),weights_only=True,map_location='cpu')
    if data.get('format') not in {PPO_FORMAT,FORMAT,'freeway-survival-v1','freeway-parked-v1'}:
        raise ValueError('Use the archived evaluator for waypoint and intersection checkpoints.')
    return data


def agent_from_checkpoint(data, config, *, resume=False, warm=False):
    target=observation_schema(config['task']['schema'])
    source=data['schema']
    if data['config'].get('teacher') or data['config'].get('auxiliary_loss'):
        raise ValueError('Use the archived evaluator for policies trained with guidance.')
    action_map=data.get('actions',data['config'].get('actions'))
    if action_map!=[a.to_dict() for a in ACTIONS]:
        raise ValueError('checkpoint action mapping differs from the environment')
    if data['format']==PPO_FORMAT:
        compatible=({source['version'],target['version']}=={FOCUS_SCHEMA,TRAFFIC_SCHEMA} and not resume)
        if (source!=target and not compatible) or 'promotion' not in config:
            raise ValueError('PPO checkpoint and task observation schemas or algorithm differ')
        learner=PPO(config['seed'],target['scales'],config['agent'])
        if resume:
            if 'optimizer' not in data:
                raise ValueError('PPO resume needs a recovery checkpoint')
            keys=('stage','task','seed','agent','prior_tasks','promotion','training_tasks','train_cities')
            if any(data['config'].get(key)!=config.get(key) for key in keys):
                raise ValueError('PPO resume requires the original task, promotion gates and learner settings')
            learner.restore(data)
        else:
            weights=data
            if compatible:
                weights={key:dict(data[key]) for key in ('actor','critic')}
                for values in weights.values():
                    old=values['0.weight']
                    expanded=old.new_zeros((old.shape[0],len(target['names'])))
                    width=min(old.shape[1],expanded.shape[1])
                    expanded[:,:width]=old[:,:width]
                    values['0.weight']=expanded
            learner.load_weights(weights)
        return learner
    if 'promotion' in config:
        raise ValueError('PPO training requires PPO weights')
    if source!=target:
        compatible=(warm and source.get('version')=='survival-rays-v1' and target['version']=='survival-parked-v1'
                    and source['names']==target['names'] and source['scales']==target['scales']
                    and not torch.count_nonzero(data['online']['0.weight'][:,27:]).item())
        if not compatible:
            raise ValueError('checkpoint and task observation schemas differ')
    learner=DQN(config['seed'],target['scales'],config['agent'])
    if resume:
        if 'optimizer' not in data:
            raise ValueError('resume needs a recovery checkpoint with optimizer and replay')
        old=data['config']
        if data['format']==FORMAT:
            same=all(old[k]==config[k] for k in ('stage','task','seed','agent'))
        else:
            task=config['task']
            same=(data['format']=='freeway-survival-v1' and task['mode']=='clear'
                  and task['reward']==old.get('variant') and task['horizon']==old.get('horizon')
                  and task['action_repeat']==old.get('repeat') and config['seed']==old.get('seed')
                  and not task.get('finish_on_pass') and not task.get('pass_bonus')
                  and all(old.get(k)==v for k,v in config['agent'].items()))
        if not same:
            raise ValueError('resume requires the original task and learner settings')
        learner.restore(data)
    else:
        learner.load_weights(data['online'])
    return learner


def run_evaluation(agent, settings, scenarios, gamma, record=None):
    results=[]
    for i,case in enumerate(scenarios):
        episode=rollout(Environment(settings),case,agent.choose,gamma=gamma)
        row=episode['summary']
        if record is not None:
            record(i,episode)
        results.append(row)
    return assess(results)


def ppo_evaluation(agent, settings, config, suite, *, stochastic=False, count=None, record=None, density=1,
                   policy=None, cases=None, action_seed=91_397):
    if 'validation_collision_penalty' in settings:
        settings=dict(settings,collision_penalty=settings['validation_collision_penalty'])
    focused=settings['reward']=='conflict'
    count=count or settings.get('focus_cases',config['validation_episodes'])
    if cases is None:
        if focused:
            cases=focus_suite('validation' if suite=='diagnostic' else suite,count)
        else:
            cases=obstacle_suite(settings,count,density) if suite=='diagnostic' else survival_suite(settings,suite,count)
    rows=[]
    for i,case in enumerate(cases):
        rng=torch.Generator().manual_seed(action_seed+i)
        choose=policy or (lambda obs:agent.choose(obs+(0.,)*max(0,len(agent.scales)-len(obs)),
                                                 stochastic=stochastic,rng=rng))
        episode=rollout(Environment(settings),case,choose,gamma=config['agent']['gamma'])
        if record is not None:
            record(i,episode)
        rows.append(episode['summary'])
    return assess_focus(rows,settings['focus_gates']) if focused else assess_survival(rows,settings['mode'],config['promotion'])


def ppo_promotion(result, retention, stages=None):
    gates=dict(result['gates'])
    for i,previous in zip(stages or range(1,len(retention)+1),retention):
        gates[f'retain_stage_{i}']=all(previous['gates'].values())
    return gates


def ppo_validation(agent, config, record=None):
    result=ppo_evaluation(agent,config['task'],config,'validation',record=record)
    retention=[ppo_evaluation(agent,prior,config,'validation',count=config['retention_episodes'])
               for prior in config['prior_tasks']]
    if config['task']['reward']!='conflict':
        result['gates']=ppo_promotion(result,retention,config.get('retention_stages'))
    result['retention']=retention
    return result


def ppo_score(result, gates, *, mixed=False):
    m=result['summary']
    if 'success_rate' in m:
        return [all(gates.values()),m['success_rate'],-m['collision_rate'],-m['timeout_rate']]
    active=min(1.,m['median_distance']/600)*m['median_latter_moving']
    if mixed:
        retained=sum(v for k,v in gates.items() if k.startswith('retain_stage_'))
        return [all(gates.values()),retained,gates['local'] and gates['parking'],
                sum(gates.values()),m['survival_rate'],-m['vehicle_collision_rate'],
                m['avoidance_rate'],-m['local_rate'],-m['parking_rate'],active,m['median_coverage']]
    return [all(gates.values()),sum(gates.values()),m['survival_rate'],
            active,-m['local_rate'],-m['offroad'],m['avoidance_rate']]


GAMEPLAY_GATES=('survival','vehicle_collisions','avoidance','encounters','moving','parking','local','coverage','distance')


def ppo_gameplay_score(result):
    """Rank full-traffic play independently of the curriculum and its retention gates."""
    m=result['summary']
    gates=result['gates']
    active=all(gates[gate] for gate in ('moving','parking','local','coverage','distance'))
    return (all(gates[gate] for gate in GAMEPLAY_GATES),active,m['survival_rate'],
            -m['vehicle_collision_rate'],m['avoidance_rate'],m['median_moving'],
            m['median_latter_moving'],-m['parking_rate'],-m['local_rate'],m['median_coverage'])


def obstacle_readiness(result,limits):
    m=result['summary']
    # Count physical passes once, including those that switch roads.
    distinct=sum(e.get('genuine_pass') or e.get('maneuver')=='detour'
                 for row in result['cases'] for e in row.get('parked_maneuvers',[]))
    m['sustained_maneuvers']=distinct
    m['pass_or_detour_rate']=distinct/max(1,m['traffic_encounters'])
    return dict(survival=m['survival_rate']>=limits['survival'],
                engagement=m['with_encounter']>=limits['with_encounter'],
                avoidance=m['avoidance_rate']>=limits['avoidance'],
                sustained_maneuver=m['pass_or_detour_rate']>=limits['pass_or_detour'],
                parking=m['parking_rate']<=limits['parking_max'],local=m['local_rate']<=limits['local_max'])


def obstacle_improving(validations):
    """An extension needs increasing sustained avoidance with continued exposure."""
    if len(validations)<3:
        return False
    old=validations[-3]['diagnostic']['summary']
    last=validations[-1]['diagnostic']['summary']
    return (last['with_encounter']>=.50 and last['avoidance_rate']>=.35
            and last['pass_or_detour_rate']>=old['pass_or_detour_rate']+.10
            and last.get('sustained_maneuvers',last['genuine_passes'])>
                old.get('sustained_maneuvers',old['genuine_passes'])
            and last['local_rate']<=.25)


def run_ppo(config,out,*,resume=None,initial=None,extend=False):
    """Collect on-policy rollouts and validate each stage before publishing its weights."""
    task=config['task']
    mix=task.get('training_mix')
    gameplay_tuning=task.get('gameplay_tuning',False)
    preserve_validation=mix or gameplay_tuning
    train_cities=tuple(config.get('train_cities',TRAIN_CITIES))
    clock=perf_counter()
    focused=task['reward']=='conflict'
    schema=observation_schema(task['schema'])
    rng=random.Random(config['seed'])
    start=read_checkpoint(resume or initial) if resume or initial else None
    if resume:
        learner=agent_from_checkpoint(start,config,resume=True)
        state=start['state']
        rng.setstate(start['scenario_rng'])
    else:
        learner=(agent_from_checkpoint(start,config) if start else PPO(config['seed'],schema['scales'],config['agent']))
        if task.get('zero_vehicle_transfer'):
            if start is None or start['config']['stage']!=1 or config['stage']!=2:
                raise ValueError('vehicle-input initialization is only valid for Stage 1 to Stage 2 transfer')
            learner.clear_vehicle_inputs()
        state=dict(episodes=0,physics_frames=0,best_score=[],promoted=False)
    curriculum=task.get('obstacle_curriculum',False)
    densities=task.get('practice_densities',[1])
    if curriculum and (not densities or any(not isinstance(n,int) or n<1 for n in densities)
                       or sorted(set(densities))!=densities or not 0.<=task['practice_clear_fraction']<=1.):
        raise ValueError('practice needs increasing positive densities and a traffic-free fraction from zero to one')
    state.setdefault('obstacle_level',0)
    elapsed=state.get('training_seconds',0.)
    if mix:
        from math import gcd
        divisor=gcd(*mix.values())
        mix_block=[mode for mode,weight in mix.items() for _ in range(weight//divisor)]
        state.setdefault('mix_queue',[])
        state.setdefault('mix_totals',{mode:{'episodes':0,'decisions':0,'cutoffs':0} for mode in mix})
    if out.exists() and (not resume or Path(resume).resolve()!=(out/'last.resume.pt').resolve()):
        raise ValueError('choose a fresh output or resume using this run’s last.resume.pt')
    if config['decisions']<=learner.decisions:
        raise ValueError('set --decisions above the saved decision count')
    out.mkdir(parents=True,exist_ok=True)
    (out/'episodes').mkdir(exist_ok=True)
    budget=config['decisions']
    if resume:
        try:
            saved_progress=json.loads((out/'progress.json').read_text())
        except FileNotFoundError:
            saved_progress=start.get('state',{}).get('progress')
    else:
        saved_progress=None
    progress=saved_progress or dict(training=[],validation=[],optimization=[],best=None)
    if resume:
        for name,key in (('training','cumulative_decisions'),('validation','decisions'),('optimization','decisions')):
            progress[name]=[r for r in progress[name] if r[key]<=learner.decisions]
        if progress['best'] and progress['best']['decisions']>learner.decisions:
            progress['best']=state.get('best')
    if resume and not (out/'best.pt').exists() and state.get('best_file'):
        original=Path(resume).parent/state['best_file']
        if original.is_file():
            atomic(out/'best.pt',lambda f:f.write(original.read_bytes()))
    write_json(out/'configuration.json',dict(config,observation=schema,train_cities=train_cities,
               validation_cities=VALID_CITIES,test_cities=LEGACY_TEST_CITIES+NEW_TEST_CITIES,
               initialized_from=str(initial) if initial else start.get('state',{}).get('initialized_from') if start else None))
    state.setdefault('initialized_from',str(initial) if initial else None)
    fixed=(0,config['validation_episodes']//2)

    def live(phase,scenario=None,row=None):
        write_json(out/'live.json',dict(phase=phase,algo='ppo',stage=config['stage'],episode=state['episodes'],
            decisions=learner.decisions,decision_budget=budget,physics_frames=state['physics_frames'],
            optimizer_updates=learner.updates,lr=config['agent']['lr'],ppo=learner.metrics,
            training_mix=state.get('mix_totals'),
            rollout=len(learner.buffer),rollout_capacity=config['agent']['rollout'],
            episode_return=row['cumulative'] if row else None,components=row['components'] if row else {},
            spawn={'seed':scenario.spawn.seed} if scenario else None,
            recent=summarize(progress['training'][-20:]),best=progress['best']['file'] if progress['best'] else None,
            parked_density=densities[state['obstacle_level']] if curriculum else None,
            diagnostic=progress['validation'][-1].get('diagnostic',{}).get('summary') if progress['validation'] else None,
            validation={k:v for k,v in progress['validation'][-1].items() if k in {'summary','gates'}}
            if progress['validation'] else None))

    def recorder(prefix,indices=()):
        outcomes=set()
        def record(i,episode):
            row=episode['summary']
            if i in indices or row['outcome'] not in outcomes:
                key=f'{prefix}-{i:02}'
                row['recording']=key
                outcomes.add(row['outcome'])
                write_episode(out/'episodes'/f'{key}.json.gz',episode)
        return record

    def validate():
        live('validation')
        number=learner.decisions
        indices=(0,1,8,9) if preserve_validation else range(task.get('focus_cases',config['validation_episodes']))
        record=recorder(f'decision-{number:06}',indices)
        if gameplay_tuning:
            result=ppo_evaluation(learner,task,config,'validation',record=record)
            result['retention']=[]
        else:
            result=ppo_validation(learner,config,record=record)
        gates=result['gates']
        retention=result['retention']
        result['decisions']=number
        if curriculum:
            density=densities[state['obstacle_level']]
            diagnostic=ppo_evaluation(learner,task,config,'diagnostic',count=task['diagnostic_episodes'],
                                      record=recorder(f'diagnostic-{number:06}',range(task['diagnostic_episodes'])))
            diagnostic['readiness']=obstacle_readiness(diagnostic,task['practice_gates'])
            practice=diagnostic if density==1 else ppo_evaluation(
                learner,task,config,'diagnostic',count=task['diagnostic_episodes'],density=density)
            readiness=obstacle_readiness(practice,task['practice_gates'])
            result.update(diagnostic=diagnostic,practice_density=density,practice_readiness=readiness)
            if (number and state['obstacle_level']+1<len(densities) and all(readiness.values())
                    and all(all(r['gates'].values()) for r in retention)):
                state['obstacle_level']+=1
                print(f'Practice density advanced to {densities[state["obstacle_level"]]} parked cars.',flush=True)
        score=ppo_score(result,gates,mixed=bool(mix))
        if preserve_validation:
            result['checkpoint']=f'policy-{number:06}.pt'
            checkpoint(out/result['checkpoint'],config,learner,dict(state,promoted=all(gates.values()) and not gameplay_tuning))
        if gameplay_tuning:
            sampled=ppo_evaluation(learner,task,config,'validation',stochastic=True,
                                   record=recorder(f'sampled-{number:06}',indices))
            result['sampled']=sampled
            ranked=sorted((list(ppo_gameplay_score(result)),list(ppo_gameplay_score(sampled))),reverse=True)
            if ranked>state.get('best_gameplay_score',[]):
                state['best_gameplay_score']=ranked
                progress['best_gameplay']=dict(decisions=number,file=result['checkpoint'],
                                              deterministic=ppo_gameplay_score(result),stochastic=ppo_gameplay_score(sampled))
        progress['validation'].append(result)
        if score>state['best_score']:
            file=f'best-{number:06}.pt'
            state.update(best_score=score,best_file=file)
            state['focus_qualified' if focused else 'promoted']=all(gates.values()) and not gameplay_tuning
            progress['best']=state['best']=dict(file=file,decisions=number,gates=gates,score=score)
            checkpoint(out/file,config,learner,state)
            atomic(out/'best.pt',lambda f:f.write((out/file).read_bytes()))
        m=result['summary']
        failed=','.join(key for key,value in gates.items() if not value) or 'none'
        performance=(f"resolved {m['success_rate']:.1%} | collision {m['collision_rate']:.1%} | timeout {m['timeout_rate']:.1%}"
                     if focused else f"survival {m['survival_rate']:.1%} | moving {m['median_moving']:.1%}")
        print(f"PPO Stage {config['stage']} | {number:,} decisions | {performance} | "
              f"{sum(gates.values())}/{len(gates)} gates | failed {failed}",flush=True)
        if curriculum:
            d=diagnostic['summary']
            print(f"  Single-car diagnostic | encounters in {d['with_encounter']:.1%} of starts | "
                  f"cleared {d['traffic_avoided']}/{d['traffic_encounters']} | genuine passes {d['genuine_passes']} | "
                  f"median TTC at response {d['reaction_ttc']}",flush=True)
        save_progress()
        return all(gates.values()) and not gameplay_tuning

    def save_progress():
        if preserve_validation:
            state['training_seconds']=elapsed+perf_counter()-clock
            progress['training_seconds']=state['training_seconds']
        if mix:
            progress['training_mix']=state['mix_totals']
        write_json(out/'progress.json',progress)
        checkpoint(out/'last.resume.pt',config,learner,state,rng)

    def optimize(force_trace=False):
        if not learner.buffer:
            return
        before=learner.decisions-len(learner.buffer)
        validation_gap=(-learner.decisions)%config['validate_every']
        trace=(force_trace or not learner.updates or validation_gap<config['agent']['rollout']
               or before<config['decisions']//2<=learner.decisions)
        learner.optimize(trace=trace)
        progress['optimization'].append(dict(decisions=learner.decisions,updates=learner.updates,**learner.metrics))
        if trace:
            write_json(out/f'optimizer-{learner.decisions:06}.json',learner.trace)

    if not progress['validation']:
        validate()
    interval=config['validate_every']
    training_task=dict(task)
    if 'training_near_obstacle_offset' in task:
        training_task['near_obstacle_offset']=task['training_near_obstacle_offset']
    promoted=False
    while learner.decisions<budget and not promoted:
        episode_task=task
        if focused:
            scenario=focus_scenario(rng,TRAIN_CITIES,state['episodes'])
        elif curriculum:
            count=state['episodes']
            ratio=task['practice_clear_fraction']
            clear=int((count+1)*ratio)>int(count*ratio)
            scenario=(survival_scenario(dict(training_task,mode='clear'),rng,TRAIN_CITIES) if clear else
                      obstacle_practice(training_task,rng,TRAIN_CITIES,densities[state['obstacle_level']]))
        elif mix:
            if not state['mix_queue']:
                state['mix_queue']=mix_block.copy()
                rng.shuffle(state['mix_queue'])
            episode_task=config['training_tasks'][state['mix_queue'].pop()]
            scenario=survival_scenario(episode_task,rng,TRAIN_CITIES)
        else:
            scenario=survival_scenario(training_task,rng,train_cities)
        base=state['physics_frames']
        live('training',scenario)
        def collect(row,following):
            learner.collect(row,following)
            state['physics_frames']=base+row['end']
            if len(learner.buffer)==config['agent']['rollout']:
                optimize(force_trace=learner.decisions==budget)
            if learner.decisions%128==0:
                live('training',scenario,row)

        limit=min(budget-learner.decisions,interval-learner.decisions%interval)
        episode=rollout(Environment(episode_task),scenario,lambda obs:learner.choose(obs,stochastic=True),
                        limit=limit,collect=collect,gamma=config['agent']['gamma'])
        state['episodes']+=1
        row=episode['summary']
        key=f"train-{state['episodes']:05}"
        row.update(recording=key,cumulative_decisions=learner.decisions,optimizer_updates=learner.updates)
        if mix:
            row['training_mode']=episode_task['mode']
            totals=state['mix_totals'][row['training_mode']]
            totals['episodes']+=1
            totals['decisions']+=row['decisions']
            totals['cutoffs']+=row['outcome']=='budget_cutoff'
        if row['outcome'] not in {r['outcome'] for r in progress['training']}:
            write_episode(out/'episodes'/f'example-{row["outcome"]}.json.gz',episode)
        if row['traffic_avoided'] and not (out/'episodes'/'example-avoidance.json.gz').exists():
            write_episode(out/'episodes'/'example-avoidance.json.gz',episode)
        write_episode(out/'episodes'/f'{key}.json.gz',episode)
        expired=state['episodes']-config['record_training']
        if expired>0:
            (out/'episodes'/f'train-{expired:05}.json.gz').unlink(missing_ok=True)
        progress['training'].append(row)
        if learner.decisions%interval==0 or learner.decisions==budget:
            if learner.decisions==budget:
                optimize(force_trace=True)
            promoted=validate()
            if learner.decisions==budget and not promoted and extend and budget<config['maximum_decisions']:
                recent=progress['validation'][-3:]
                if focused:
                    improved=focus_improving(recent)
                elif curriculum:
                    improved=obstacle_improving(progress['validation'])
                elif task.get('avoidance_extension') or config.get('retention_stages') or config.get('avoidance_extension'):
                    improved=moving_improving(recent)
                else:
                    improved=(len(recent)>1 and max(ppo_score(r,r['gates']) for r in recent[1:])>
                              ppo_score(recent[0],recent[0]['gates']))
                if improved:
                    budget=min(budget+config['extension'],config['maximum_decisions'])
                    state['extensions']=state.get('extensions',[])+[budget]
                    print(f'Improving validation: extending Stage {config["stage"]} to {budget:,} decisions.',flush=True)
        else:
            save_progress()

    checkpoint(out/'final.pt',config,learner,state)
    if preserve_validation:
        from rl.visualization.plots import plot
        plot(out,out/'learning.png')
        live('ready for gameplay comparison' if gameplay_tuning else
             'validation passed' if state['promoted'] else 'stopped at validation gate')
        return state['promoted']

    # Evaluate both inference modes on fresh starts after selection.
    selected=agent_from_checkpoint(read_checkpoint(out/'best.pt'),config)
    live('held-out evaluation')
    evaluations={}
    for name,policy in (('best',selected),('final',learner)):
        evaluations[name]={}
        for stochastic in (False,True):
            mode='stochastic' if stochastic else 'deterministic'
            evaluations[name][mode]=ppo_evaluation(policy,task,config,'fresh',stochastic=stochastic,
                                                    record=recorder(f'fresh-{name}-{mode}',fixed))
    write_json(out/'held_out.json',evaluations)
    from rl.visualization.plots import plot
    plot(out,out/'learning.png')
    qualified=state.get('focus_qualified',False) if focused else state['promoted']
    live(('focused practice qualified' if focused else 'promoted') if qualified else 'stopped at validation gate')
    return qualified


def moving_improving(recent):
    if len(recent)<3:
        return False
    old,last=(r['summary'] for r in (recent[0],recent[-1]))
    return (last['with_encounter']>=.40 and last['traffic_avoided']>old['traffic_avoided']
            and last['avoidance_rate']>=old['avoidance_rate']+.10 and last['local_rate']<=.20)


def focus_improving(recent):
    if len(recent)<3:
        return False
    old,last=(r['summary'] for r in (recent[0],recent[-1]))
    return last['success_rate']>=.40 and last['success_rate']>=old['success_rate']+.10


def run(config, out, *, resume=None, initial=None):
    task=config['task']
    start=read_checkpoint(resume or initial or task['start'])
    learner=agent_from_checkpoint(start,config,resume=bool(resume),warm=not resume)
    if out.exists() and not resume:
        raise ValueError('output directory exists; choose another path or explicitly resume')
    if resume and out.exists():
        saved=out/'last.resume.pt'
        if not saved.exists() or saved.resolve()!=model_path(resume).resolve():
            raise ValueError('resume into an existing run using its own last.resume.pt')
    if learner.decisions>=config['decisions']:
        raise ValueError('set --decisions above the saved decision count')
    out.mkdir(parents=True,exist_ok=True)
    (out/'episodes').mkdir(exist_ok=True)
    rng=random.Random(config['seed'])
    state=dict(episodes=0,physics_frames=0,best_score=[],level=0)
    if resume:
        state.update(start['state'])
        rng.setstate(start['scenario_rng'])
    existing=out/'progress.json'
    progress=json.loads(existing.read_text()) if resume and existing.exists() else dict(training=[],validation=[],best=None)
    if progress['training']:
        # Recovery can lag behind the last log entry after an interrupted write.
        progress['training']=[r for r in progress['training'] if r['cumulative_decisions']<=learner.decisions]
        progress['validation']=[r for r in progress['validation'] if r['decisions']<=learner.decisions]
    gamma=config['agent']['gamma']
    levels=task.get('levels',[task.get('difficulty','partial')])
    def stage_settings():
        return dict(task,difficulty=levels[state['level']])

    available=sorted(set(TRAIN_CITIES+VALID_CITIES+LEGACY_TEST_CITIES+NEW_TEST_CITIES))
    write_json(out/'configuration.json',dict(config,observation=observation_schema(task['schema']),
              train_cities=TRAIN_CITIES,validation_cities=VALID_CITIES,test_cities=available))

    def live(phase):
        write_json(out/'live.json',dict(phase=phase,episode=state['episodes'],decisions=learner.decisions,
            decision_budget=config['decisions'],physics_frames=state['physics_frames'],optimizer_updates=learner.updates,
            epsilon=learner.epsilon,lr=config['agent']['lr'],loss=learner.last_loss,
            replay=len(learner.memory),replay_capacity=config['agent']['replay_capacity'],
            recent=summarize(progress['training'][-20:]),best=progress['best'],
            difficulty=levels[state['level']],validation=progress['validation'][-1] if progress['validation'] else None))

    def validate():
        picked=set()
        def record(i,episode):
            row=episode['summary']
            if i in (0,8,9,20,21) or row['outcome'] not in picked:
                key=f'decision-{learner.decisions:06}-{i:02}'
                row['recording']=key
                write_episode(out/'episodes'/f'{key}.json.gz',episode)
                picked.add(row['outcome'])
        settings=stage_settings()
        result=run_evaluation(learner,settings,validation_suite(settings),gamma,record)
        result.update(decisions=learner.decisions,difficulty=levels[state['level']])
        progress['validation'].append(result)
        result_metrics=result.get('blocked',result['summary'])
        score=[state['level'],all(result['gates'].values()),sum(result['gates'].values()),
               result_metrics['active_pass_rate'] if task['mode']=='parked' else result_metrics['median_latter_moving'],
               result_metrics['passes'],-result_metrics['collision_rate']]
        if score>state['best_score']:
            state['best_score']=score
            progress['best']='best'
            checkpoint(out/'best.pt',config,learner,state)
        if learner.decisions and all(result['gates'].values()) and state['level']+1<len(levels):
            state['level']+=1
        print(f"Decisions {learner.decisions:,} | gates {sum(result['gates'].values())}/{len(result['gates'])}",flush=True)

    def transition(row,next_obs):
        learner.learn(Transition(row['observation'],row['action'],row['reward'],next_obs,
                                 row['terminated'],row['truncated']),
                      trace=(learner.updates==0 or (learner.decisions+1)%2500==0))

    if not progress['validation']:
        live('validation')
        validate()
        write_json(out/'progress.json',progress)
        checkpoint(out/'last.resume.pt',config,learner,state,rng)
    interval=config['validate_every']
    while learner.decisions<config['decisions']:
        live('training')
        settings=stage_settings()
        scenario=sample(settings,rng,state['episodes'])
        limit=min(config['decisions']-learner.decisions,interval-learner.decisions%interval)
        episode=rollout(Environment(settings),scenario,lambda obs:learner.choose(obs,training=True),
                        limit=limit,collect=transition,gamma=gamma)
        state['episodes']+=1
        state['physics_frames']+=episode['summary']['frames']
        key=f"train-{state['episodes']:04}"
        episode['summary'].update(recording=key,cumulative_decisions=learner.decisions,optimizer_updates=learner.updates)
        write_episode(out/'episodes'/f'{key}.json.gz',episode)
        progress['training'].append(episode['summary'])
        if learner.decisions%interval==0 or learner.decisions==config['decisions']:
            live('validation')
            validate()
            if learner.trace is not None:
                write_json(out/f'optimizer-{learner.trace["decisions"]:06}.json',learner.trace)
            write_json(out/'progress.json',progress)
            checkpoint(out/'last.resume.pt',config,learner,state,rng)
        else:
            write_json(out/'progress.json',progress)
    checkpoint(out/'final.pt',config,learner,state)
    live('complete')


def recovery_refinement_rank(current, baseline, margin, wall_gain):
    """Screen both modes on the same validation cases before comparing gains."""
    pairs=[(current[mode]['summary'],baseline[mode]['summary']) for mode in ('deterministic','stochastic')]
    wall='building obstruction'
    deltas=[{cause:row['success_rate']-old['by_cause'][cause]['success_rate']
             for cause,row in new['by_cause'].items()} for new,old in pairs]
    walls=[delta[wall] for delta in deltas]
    nonwall=[value for delta in deltas for cause,value in delta.items() if cause!=wall]
    eps=1e-9
    retention=min(nonwall)>=-margin-eps
    clean=all(new['clean']/new['episodes']>=old['clean']/old['episodes']-margin-eps for new,old in pairs)
    continuation=all(new['forward_continuation']/new['episodes']>=
                     old['forward_continuation']/old['episodes']-margin-eps for new,old in pairs)
    contacts=all(new['contact_frames']<=old['contact_frames']*1.1 for new,old in pairs)
    overall=all(new['success_rate']>=old['success_rate']-eps for new,old in pairs)
    improves_wall=min(walls)>=margin-eps and sum(walls)/2>=wall_gain-eps
    eligible=retention and clean and continuation and contacts and overall and improves_wall
    weakest=min(row['success_rate'] for new,_ in pairs for row in new['by_cause'].values())
    score=[eligible,retention,clean,continuation,contacts,overall,sum(walls)/2,
           sum(new['success_rate'] for new,_ in pairs)/2,weakest,sum(new['clean'] for new,_ in pairs),
           -sum(new['additional_contacts'] for new,_ in pairs),-sum(new['contact_frames'] for new,_ in pairs),
           sum(new['forward_continuation'] for new,_ in pairs),
           -sum(new['mean_escape_seconds'] or 12. for new,_ in pairs)]
    return dict(eligible=eligible,score=score,category_deltas=deltas,wall_gain=sum(walls)/2,
                retention=retention,clean=clean,continuation=continuation,contacts=contacts,overall=overall)


def specialized_recovery(args):
    """Warm-start PPO on certified recovery scenarios and select on fixed validation."""
    from concurrent.futures import ProcessPoolExecutor
    from hashlib import sha256
    from rl.visualization.plots import plot_recovery

    out=args.output or ROOT/'experiments/ppo-specialized-recovery'
    recovery=out/'last.resume.pt' if args.resume=='current' else args.resume
    started=perf_counter()
    original=read_checkpoint(recovery or args.start or 'best-gameplay')
    if recovery:
        if resolve_path(recovery).resolve()!=(out/'last.resume.pt').resolve():
            raise ValueError('resume specialized recovery using the selected run’s last.resume.pt')
        config=original['config']
        bank_bytes=(out/'cases.json').read_bytes()
        if config['recovery_bank_sha256']!=sha256(bank_bytes).hexdigest():
            raise ValueError('recovery case bank changed since checkpointing')
        rng=random.Random()
        rng.setstate(original['scenario_rng'])
        state=original['state']
        progress=json.loads((out/'progress.json').read_text())
        for key,counter in (('training','decisions'),('validation','decisions'),('optimization','decisions')):
            progress[key]=[row for row in progress[key] if row[counter]<=original['decisions']]
    else:
        if not args.recovery_bank:
            raise ValueError('specialized recovery needs --recovery-bank with certified training and validation cases')
        bank_bytes=resolve_path(args.recovery_bank).read_bytes()
        config=load_run_config(args.config or PPO_CONFIG,4,args.preset)
        config['agent']=dict(original['config']['agent'],lr=args.learning_rate or .0001)
        config['recovery_bank_sha256']=sha256(bank_bytes).hexdigest()
        config['initialized_from']=str(model_path(args.start or 'best-gameplay'))
        config.setdefault('training_mix',dict(zip(RECOVERY_CAUSES,(25,25,10,10,5,25))))
        if args.seed is not None:
            config['seed']=args.seed
        rng=random.Random(config['seed'])
        state=dict(episodes=0,best_score=[],mix_queue=[],training_seconds=0.,promoted=False)
        progress=dict(training=[],validation=[],optimization=[],best=None)
    base_seconds=state['training_seconds']
    budget=args.decisions or config['decisions']
    if budget<1 or budget>config['maximum_decisions'] or (recovery and budget<=original['decisions']):
        raise ValueError(f'choose a recovery budget above the saved count and at most {config["maximum_decisions"]}')
    config['decisions']=budget
    bank=json.loads(bank_bytes)
    train=[case for cause in RECOVERY_CAUSES for case in bank['training'][cause]]
    fixed=[case for cause in RECOVERY_CAUSES for case in bank['validation'][cause]]
    train_cities=[case['seed'] for case in train]
    valid_cities=[case['seed'] for case in fixed]
    if len(set(train_cities+valid_cities))!=len(train_cities)+len(valid_cities):
        raise ValueError('recovery training and validation cases need distinct cities')
    learner=agent_from_checkpoint(original,config,resume=bool(recovery))
    if not recovery:
        out.mkdir(parents=True,exist_ok=False)
        (out/'cases.json').write_bytes(bank_bytes)
    (out/'episodes').mkdir(exist_ok=True)
    write_json(out/'configuration.json',dict(config,observation=original['schema'],train_cities=train_cities,
                                             validation_cities=valid_cities,test_cities=[]))

    def save(phase):
        state['training_seconds']=base_seconds+perf_counter()-started
        progress['training_seconds']=state['training_seconds']
        write_json(out/'progress.json',progress)
        checkpoint(out/'last.resume.pt',config,learner,state,rng)
        write_json(out/'live.json',dict(algo='ppo',stage='recovery',phase=phase,decisions=learner.decisions,
                                        decision_budget=budget,lr=config['agent']['lr'],ppo=learner.metrics,
                                        best=progress['best'],validation=progress['validation'][-1]['summary']
                                        if progress['validation'] else None))

    def optimize(trace=False):
        learner.optimize(trace=trace)
        progress['optimization'].append(dict(decisions=learner.decisions,updates=learner.updates,**learner.metrics))
        if trace and learner.trace is not None:
            write_json(out/f'optimizer-{learner.decisions:06}.json',learner.trace)

    def validate(pool):
        number=learner.decisions
        policy=out/f'policy-{number:06}.pt'
        checkpoint(policy,config,learner,state)
        outcomes={}
        for mode in ('deterministic','stochastic'):
            jobs=[pool.submit(evaluate_recovery_group,policy,out,f'decision-{number:06}',mode,
                              list(enumerate(fixed))[i:i+10],661_077) for i in range(0,len(fixed),10)]
            cases=[row for job in jobs for row in job.result()]
            summary=recovery_metrics(cases)
            summary['by_cause']={cause:recovery_metrics([row for row in cases if row['behavior']==cause])
                                 for cause in RECOVERY_CAUSES}
            outcomes[mode]=dict(summary=summary,cases=cases)
        greedy=outcomes['deterministic']['summary']
        sampled=outcomes['stochastic']['summary']
        weakest=min(row['success_rate'] for row in greedy['by_cause'].values())
        score=[greedy['success_rate']>=.90 and weakest>=.80,greedy['success_rate'],
               weakest,greedy['clean'],sampled['success_rate'],greedy['forward_continuation'],-greedy['contact_frames']]
        result=dict(decisions=number,checkpoint=policy.name,summary=greedy,
                    cases=outcomes['deterministic']['cases'],sampled=outcomes['stochastic'])
        if 'recovery_retention_margin' in config and progress['validation']:
            initial=progress['validation'][0]
            rank=recovery_refinement_rank(outcomes,{'deterministic':initial,'stochastic':initial['sampled']},
                                          config['recovery_retention_margin'],config['recovery_wall_gain'])
            result['refinement']=rank
            score=rank['score']
        progress['validation'].append(result)
        first_refinement=bool('recovery_retention_margin' in config and number and
                              progress['best'] and not progress['best']['decisions'])
        if not progress['best'] or first_refinement or score>state['best_score']:
            state['best_score']=score
            progress['best']=dict(decisions=number,checkpoint=policy.name,score=score)
        print(f'{number:,} decisions | deterministic {greedy["successes"]}/{len(fixed)} '
              f'({greedy["clean"]} clean) | sampled {sampled["successes"]}/{len(fixed)}',flush=True)
        save('validation complete')

    interval=config['validate_every']
    repeat=config['task']['action_repeat']
    mix=[cause for cause,weight in config['training_mix'].items() for _ in range(weight//5)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        if not progress['validation']:
            validate(pool)
        while True:
            while learner.decisions<budget:
                if not state['mix_queue']:
                    state['mix_queue']=mix.copy()
                    rng.shuffle(state['mix_queue'])
                cause=state['mix_queue'].pop()
                case=rng.choice(bank['training'][cause])
                limit=min(budget-learner.decisions,interval-learner.decisions%interval)

                def collect(row,obs):
                    learner.collect(row,obs)
                    if len(learner.buffer)==config['agent']['rollout']:
                        optimize(not learner.updates or interval-learner.decisions%interval<=config['agent']['rollout'])

                episode=recovery_episode(case,lambda obs:learner.choose(obs,stochastic=True),repeat,
                                         collect=collect,limit=limit,stop_on_escape=True)
                state['episodes']+=1
                row=dict(episode['summary'],decisions=learner.decisions,episode_decisions=len(episode['decisions']))
                progress['training'].append(row)
                if learner.decisions%interval==0 or learner.decisions==budget:
                    if learner.decisions==budget and learner.buffer:
                        optimize(True)
                    validate(pool)
                elif state['episodes']%25==0:
                    save('training')
            if budget!=50000 or args.decisions is not None:
                break
            rows=progress['validation']
            early,last=rows[-3],rows[-1]
            gain=last['summary']['success_rate']-early['summary']['success_rate']
            extend=(gain>=.05 and last['summary']['clean']>=early['summary']['clean']
                    and last['sampled']['summary']['success_rate']>=early['sampled']['summary']['success_rate']
                    and progress['best']['decisions']==budget and not state['best_score'][0])
            progress['budget_review']=dict(extend=extend,gain=gain,from_decisions=early['decisions'])
            if not extend:
                break
            budget=config['decisions']=100000
            save('extension')
    checkpoint(out/'final.pt',config,learner,state)
    save('complete')
    plot_recovery(progress,out/'learning.png')


def train_main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algo',choices=['dqn','ppo'],default='dqn')
    parser.add_argument('--stage',choices=['1','2','3','4','all'],default='1')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--preset')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--decisions',type=int,help='absolute decision limit, including restored decisions')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',nargs='?',const='current')
    parser.add_argument('--start',help='policy file or model alias for a new training run')
    parser.add_argument('--learning-rate',type=float,help='Adam learning rate for a new PPO fine-tuning run')
    parser.add_argument('--recovery-bank',type=Path,help='certified cases for the specialized recovery preset')
    parser.add_argument('--continue-curriculum',action='store_true',help='after the chosen PPO stage passes, continue through Stage 4')
    args=parser.parse_args(argv)
    if args.output is not None:
        args.output=resolve_path(args.output)
    if args.resume and args.resume!='current':
        args.resume=resolve_path(args.resume)
    if args.resume and args.start:
        parser.error('Choose a recovery checkpoint or a new starting policy.')
    if args.learning_rate is not None and (args.algo!='ppo' or args.resume or args.learning_rate<=0):
        parser.error('A positive learning rate can be set for a new PPO run.')
    try:
        torch.set_num_threads(1)
        if args.algo=='ppo':
            if args.preset in ('specialized-recovery','recovery-refinement'):
                if args.stage!='4' or args.continue_curriculum:
                    raise ValueError('specialized recovery is a standalone Stage 4 PPO experiment')
                specialized_recovery(args)
                return
            ppo_command(args)
            return
        if args.stage=='all' or args.continue_curriculum:
            raise ValueError('sequential training is available for PPO')
        stage=int(args.stage)
        out=args.output or ROOT/'experiments'/f'dqn-stage-{stage}'
        config=load_run_config(args.config or CONFIG,stage,args.preset)
        if args.seed is not None:
            config['seed']=args.seed
        if args.decisions is not None:
            config['decisions']=args.decisions
        if config['validate_every']<=0:
            raise ValueError('validate_every must be positive')
        resume=out/'last.resume.pt' if args.resume=='current' else args.resume
        run(config,out,resume=resume,initial=args.start)
    except (ValueError,KeyError,FileNotFoundError) as error:
        parser.error(str(error))


def ppo_command(args):
    all_stages=args.stage=='all'
    sequence=all_stages or args.continue_curriculum
    if all_stages and (args.start or args.resume not in (None,'current') or args.preset):
        raise ValueError('A sequential run starts from random weights and resumes by its own output prefix')
    path=args.config or PPO_CONFIG
    first_stage=1 if all_stages else int(args.stage)
    stage_numbers=range(first_stage,5) if sequence else (first_stage,)
    first=load_run_config(path,stage_numbers[0],args.preset)
    default_seed=args.seed if args.seed is not None else first['seed']
    prefix=args.output or ROOT/'experiments'/f'ppo-{default_seed}'
    if not all_stages and args.resume and not args.preset:
        original=prefix if args.output else prefix.with_name(f'{prefix.name}-stage-{first_stage}')
        recovery=original/'last.resume.pt' if args.resume=='current' else Path(args.resume)
        first=read_checkpoint(recovery)['config']
    direct=first['task'].get('transfer_from_stage')==1 and first_stage==3
    phases=[(stage,False) for stage in stage_numbers]
    if sequence and first['task']['reward']=='conflict':
        phases.insert(1,(2,True))
    seed=args.seed if args.seed is not None else first['seed']
    previous=None
    reward_override={}
    for index,(stage,reentry) in enumerate(phases):
        config=load_run_config(path,stage,args.preset if index==0 else None)
        if 'promotion' not in config:
            raise ValueError('use a PPO curriculum configuration')
        config['seed']=seed
        if (direct or first['task']['reward']=='conflict') and (reentry or stage>first_stage):
            config['avoidance_extension']=True
        if direct:
            prior_stages=[1] if stage==3 else [1,3]
            config['prior_tasks']=[config['prior_tasks'][i-1] for i in prior_stages]
            config['retention_stages']=prior_stages
        config['task'].update(reward_override)
        for prior in config['prior_tasks']:
            prior.update(reward_override)
        config['decisions']=args.decisions if args.decisions is not None else config['decisions']
        if min(config['decisions'],config['validate_every'],config['validation_episodes'],config['retention_episodes'],
               config['record_training'],config['agent']['rollout'],config['agent']['minibatch'],config['agent']['epochs'])<=0:
            raise ValueError('PPO budgets, episode counts, rollout and optimizer sizes must be positive')
        out=(prefix.parent/f'{prefix.name}-stage-{stage}') if all_stages or not args.output or index else prefix
        if reentry:
            out=prefix.with_name(prefix.name+'-survival')
        selected=ROOT/'models/ppo'/f'{out.name}.pt'
        resume=out/'last.resume.pt' if args.resume=='current' or (args.resume and index) else args.resume
        retry_out=out.with_name(out.name+'-retry')
        if all_stages and args.resume and retry_out.exists():
            saved=json.loads((retry_out/'configuration.json').read_text())
            config['task']=saved['task']
            config['prior_tasks']=saved['prior_tasks']
            if 'movement_revisit_frames' in saved['task']:
                reward_override={'movement_revisit_frames':saved['task']['movement_revisit_frames']}
            out=retry_out
            resume=out/'last.resume.pt'
        status={}
        if sequence and args.resume and out.exists():
            status=json.loads((out/'live.json').read_text()) if (out/'live.json').is_file() else {}
            if status.get('phase') in {'promoted','focused practice qualified'}:
                previous=out/'best.pt'
                if status.get('stage')==1:
                    saved=json.loads((out/'configuration.json').read_text())
                    if 'movement_revisit_frames' in saved['task']:
                        reward_override={'movement_revisit_frames':saved['task']['movement_revisit_frames']}
                if not selected.exists():
                    selected.parent.mkdir(parents=True,exist_ok=True)
                    atomic(selected,lambda f:f.write(previous.read_bytes()))
                continue
        if sequence and not out.exists():
            resume=None
        if resume and args.decisions is None:
            restored=read_checkpoint(resume)
            config['decisions']=max([config['decisions'],*restored['state'].get('extensions',[])])
        if (resume and not all_stages and args.config is None
                and (not args.preset or index or config['task'].get('training_mix') or config['task'].get('gameplay_tuning'))):
            restored=read_checkpoint(resume)
            for key in ('task','prior_tasks','agent','promotion'):
                config[key]=restored['config'][key]
            if config['task'].get('training_mix'):
                for key in ('training_tasks','retention_stages','validate_every'):
                    config[key]=restored['config'][key]
            if 'train_cities' in restored['config']:
                config['train_cities']=restored['config']['train_cities']
            if args.seed is None:
                config['seed']=restored['config']['seed']
        initial=(args.start if index==0 else None) or previous
        mix=config['task'].get('training_mix')
        gameplay_tuning=config['task'].get('gameplay_tuning',False)
        if (mix or gameplay_tuning) and (sequence or not (resume or initial)):
            raise ValueError('gameplay fine-tuning needs a standalone run with an explicit PPO start or recovery file')
        if args.learning_rate is not None:
            config['agent']['lr']=args.learning_rate
        source_stage=2 if reentry else config['task'].get('transfer_from_stage',stage-1)
        if not resume and stage>1 and initial is None:
            initial=ROOT/'models/ppo'/f'ppo-{seed}-stage-{source_stage}.pt'
        if not resume and stage==1 and initial is not None:
            raise ValueError('Stage 1 PPO always starts from random weights; use --resume to continue')
        if initial is not None and not resume:
            source=read_checkpoint(initial)
            qualified=source['state'].get('focus_qualified' if reentry else 'promoted',False)
            allowed=(source['config']['stage'] in (3,4) if mix or gameplay_tuning
                     else source['config']['stage']==source_stage and qualified)
            if source['format']!=PPO_FORMAT or not allowed:
                raise ValueError('a new stage requires the previous stage’s best validated PPO checkpoint')
            if 'movement_revisit_frames' in source['config']['task']:
                frames=source['config']['task']['movement_revisit_frames']
                config['task']['movement_revisit_frames']=frames
                for prior in config['prior_tasks']:
                    prior['movement_revisit_frames']=frames
                for training in config.get('training_tasks',{}).values():
                    training['movement_revisit_frames']=frames
        existing_result=(status.get('phase')=='stopped at validation gate' and args.decisions is None)
        passed=False if existing_result else run_ppo(config,out,resume=resume,initial=initial,
                                                    extend=sequence and args.decisions is None)
        if gameplay_tuning:
            return
        if (not passed and stage==1 and all_stages and args.decisions is None
                and config.get('retry_movement_revisit_frames') and not retry_out.exists()):
            history=json.loads((out/'progress.json').read_text())
            best=history['best']
            best_result=next(v for v in history['validation'] if v['decisions']==best['decisions'])
            latest=history['validation'][-1]
            loop_evidence=latest['summary'].get('median_late_revisit',0)>.35
            if not loop_evidence:
                import gzip
                for recording in (r.get('recording') for r in latest['cases'] if r['circle']):
                    if recording:
                        with gzip.open(out/'episodes'/f'{recording}.json.gz','rt') as stream:
                            if late_revisit_fraction(json.load(stream)['frames'])>=.65:
                                loop_evidence=True
                                break
            if best_result['gates']['survival'] and not best_result['gates']['local'] and loop_evidence:
                reward_override={'movement_revisit_frames':config['retry_movement_revisit_frames']}
                config['task'].update(reward_override)
                print('Stage 1 retry: repeated routes verified in validation recordings. '
                      'Testing a 45-second movement-credit revisit cooldown with the same seed.',flush=True)
                out=retry_out
                passed=run_ppo(config,out,extend=True)
        if (not passed and stage==2 and all_stages and args.decisions is None
                and config.get('retry_near_obstacle_offset') and not retry_out.exists()):
            history=json.loads((out/'progress.json').read_text())
            last=history['validation'][-1]
            vehicle_hits=[r for r in last['cases'] if 'vehicle' in (r['collision_kind'] or '')]
            fast_approaches=sum(r['seconds']<=5. and r['moving_fraction']>=.70 for r in vehicle_hits)
            if vehicle_hits and fast_approaches>=len(vehicle_hits)/2:
                config['task']['training_near_obstacle_offset']=config['retry_near_obstacle_offset']
                print('Stage 2 retry: most vehicle collisions happened on early moving approaches. '
                      'Widening the bypass around the nearby parked car only during training.',flush=True)
                out=retry_out
                passed=run_ppo(config,out,initial=initial,extend=True)
        if not passed:
            print(f'Stopping at Stage {stage}: promotion criteria were not satisfied. See {out/"progress.json"}.',flush=True)
            return
        previous=out/'best.pt'
        if mix:
            return
        selected.parent.mkdir(parents=True,exist_ok=True)
        if not selected.exists():
            atomic(selected,lambda f:f.write(previous.read_bytes()))


# --- 8. Checkpoint evaluation and collision audits (rl/evaluate.py) ---
# Compare greedy and sampled policies on matched starts, then test on fresh cases.

from pathlib import Path


import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
from math import sqrt
import random
import re
import secrets

import torch



def evaluate_main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default='renewable')
    parser.add_argument('--stage',choices=(1,2,3,4),type=int)
    parser.add_argument('--preset')
    parser.add_argument('--suite',choices=('validation','original','fresh','diagnostic','independent',
                                          'gameplay-validation','matched-gameplay','recovery'),default='validation')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--inference',choices=('deterministic','stochastic','both'),default='deterministic')
    parser.add_argument('--benchmark-seed',type=int,help='scenario seed for a new independent benchmark')
    parser.add_argument('--exclude-manifest',type=Path,action='append',default=[],help='exclude cities from an earlier evaluation manifest')
    parser.add_argument('--action-seed',type=int,default=91_397,help='first scenario action-sampling seed')
    parser.add_argument('--recovery-count',type=int,default=10,help='recovery cases per obstruction type')
    parser.add_argument('--building-face-count',type=int,help='override the recovery case count for building faces')
    parser.add_argument('--near-obstruction-fraction',type=float,default=0.,help='share of recovery starts just before contact')
    parser.add_argument('--audit',action='append',metavar='NAME',
                        help='replay all moving collisions for a completed gameplay validation policy')
    parser.add_argument('--jobs',type=int,default=1,help='parallel gameplay evaluation jobs')
    parser.add_argument('--compare',action='append',metavar='NAME=CHECKPOINT',help='evaluate named policies on the same tasks')
    parser.add_argument('--tasks',nargs='+',choices=('clear','focused','parked','moving','full'),
                        default=('clear','focused','parked','moving','full'))
    args=parser.parse_args()
    if args.output is not None:
        args.output=resolve_path(args.output)
    args.exclude_manifest=[resolve_path(path) for path in args.exclude_manifest]
    try:
        torch.set_num_threads(1)
        if args.suite=='matched-gameplay':
            matched_gameplay(args)
            return
        if args.suite=='recovery':
            recovery_benchmark(args)
            return
        if args.audit:
            audit_gameplay_validation(args)
            return
        if args.suite=='gameplay-validation':
            gameplay_validation(args)
            return
        if args.suite=='independent':
            independent(args)
            return
        if args.compare:
            compare(args)
            return
        data=read_checkpoint(args.model)
        saved=data['config']
        stage=args.stage or saved.get('stage',2 if data['schema']['version']=='survival-parked-v1' else 1)
        if data['format']==PPO_FORMAT:
            cfg=saved if args.stage is None and not args.preset else load_run_config(PPO_CONFIG,stage,args.preset)
            if cfg is not saved and 'movement_revisit_frames' in saved['task']:
                cfg['task']['movement_revisit_frames']=saved['task']['movement_revisit_frames']
            if args.suite=='diagnostic' and cfg['task']['mode']!='parked':
                parser.error('the diagnostic suite is for stationary obstacles; select --stage 2')
            agent=agent_from_checkpoint(data,cfg)
            if args.output:
                (args.output/'episodes').mkdir(parents=True,exist_ok=False)
                write_json(args.output/'configuration.json',dict(cfg,observation=data['schema'],
                           train_cities=[],validation_cities=VALID_CITIES,test_cities=LEGACY_TEST_CITIES+NEW_TEST_CITIES))
            modes=('deterministic','stochastic') if args.inference=='both' else (args.inference,)
            results={}
            for mode in modes:
                def record(i,episode):
                    key=f'evaluation-{mode}-{i:03}'
                    episode['summary']['recording']=key
                    write_episode(args.output/'episodes'/f'{key}.json.gz',episode)
                results[mode]=ppo_evaluation(agent,cfg['task'],cfg,args.suite,stochastic=mode=='stochastic',
                                             record=record if args.output else None)
            if args.output:
                write_json(args.output/'held_out.json',results)
            print(json.dumps({k:{n:v for n,v in result.items() if n!='cases'} for k,result in results.items()},indent=2))
            return
        if args.suite=='diagnostic':
            parser.error('use the stationary-obstacle validation presets for DQN checkpoints')
        legacy_preset=({'B':'focused','C':'focused-bonus'}.get(saved.get('arm')) if stage==2
                       else 'v1' if saved.get('horizon')==1200 else None)
        preset=args.preset or legacy_preset
        cfg=(saved if 'task' in saved and args.stage is None and args.preset is None
             else load_run_config(CONFIG,stage,preset))
        agent=agent_from_checkpoint(data,cfg,warm=bool(args.stage))
        settings=dict(cfg['task'])
        if settings.get('levels') and 'task' in saved:
            settings['difficulty']=settings['levels'][data.get('state',{}).get('level',0)]
        if args.suite=='validation':
            cases=validation_suite(settings)
        elif settings['mode']=='clear':
            cases=[Approach(spawn,(),'clear') for spawn in suites()[args.suite]]
        else:
            parser.error('Original and fresh suites are the historical traffic-free benchmark.')
        record=None
        if args.output:
            args.output.mkdir(parents=True,exist_ok=False)
            (args.output/'episodes').mkdir()
            def record(i,episode):
                key=f'evaluation-{i:03}'
                episode['summary']['recording']=key
                write_episode(args.output/'episodes'/f'{key}.json.gz',episode)
            write_json(args.output/'configuration.json',dict(observation=data['schema'],train_cities=[],
                       validation_cities=[],test_cities=sorted({c.spawn.seed for c in cases})))
        result=run_evaluation(agent,settings,cases,cfg['agent']['gamma'],record)
        if args.output:
            write_json(args.output/'held_out.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
    except (ValueError,KeyError,FileNotFoundError) as error:
        parser.error(str(error))


def wilson_interval(survived, total):
    rate=survived/total
    z=1.95996398454
    scale=1+z*z/total
    center=(rate+z*z/(2*total))/scale
    margin=z*sqrt(rate*(1-rate)/total+z*z/(4*total**2))/scale
    return [max(0.,center-margin),min(1.,center+margin)]


def new_scenarios(task, rng, count, used):
    cases=[]
    for _ in range(count):
        city=rng.getrandbits(32)
        while city in used:
            city=rng.getrandbits(32)
        used.add(city)
        cases.append(survival_scenario(task,rng,(city,)))
    return cases


def independent_manifest(data, digest, seed, excluded=()):
    rng=random.Random(seed)
    used=set(TRAIN_CITIES+VALID_CITIES+LEGACY_TEST_CITIES+NEW_TEST_CITIES).union(
        excluded,data['config'].get('train_cities',()))
    cooldown=data['config']['task'].get('movement_revisit_frames')
    groups={}
    test_cities=[]
    for name,stage,seconds,count in (('full-60s',4,60,50),('full-120s',4,120,50),('full-300s',4,300,10),
                                    ('clear-60s',1,60,18),('moving-60s',3,60,18),('parked-60s',2,60,18)):
        task=load_run_config(PPO_CONFIG,stage)['task']
        task['horizon']=60*seconds
        if cooldown is not None:
            task['movement_revisit_frames']=cooldown
        scenarios=new_scenarios(task,rng,count,used)
        test_cities.extend(case.spawn.seed for case in scenarios)
        groups[name]=dict(task=task,cases=[asdict(case) for case in scenarios])
    return dict(observation=data['schema'],checkpoint_sha256=digest,benchmark_seed=seed,
                train_cities=[],validation_cities=[],test_cities=test_cities,groups=groups)


def evaluate_independent_group(path, out, name, group, mode, action_seed=91_397, *, motion=False):
    torch.set_num_threads(1)
    data=read_checkpoint(path)
    config=data['config']
    agent=agent_from_checkpoint(data,config)
    cases=[from_dict(case) for case in group['cases']]
    retained=set()

    def record(i,episode):
        row=episode['summary']
        categories={row['outcome']}
        if row['collision_kind']:
            categories.add(row['collision_kind'])
        if row['outcome']=='timeout' and row['traffic_avoided']:
            categories.add('survived with traffic avoidance')
        if motion:
            analysis=analyze_motion(episode)
            episode['motion_analysis']=analysis
            row['motion_analysis']=dict(analysis['totals'],
                                        stuck_details=analysis['stuck'],
                                        reverse_durations=[r['duration'] for r in analysis['reverse']])
            for reverse in analysis['reverse']:
                categories.add('reverse')
                if reverse['avoided_vehicles']:
                    categories.add('reverse avoidance')
                if reverse['collision_within_second']:
                    categories.add('reverse near contact')
                if reverse['repetitive'] or reverse['unexplained']:
                    categories.add('repetitive or unexplained reverse')
            categories.update(f"stuck {event['cause']} {event['forward_resumed']}" for event in analysis['stuck'])
            if any(e['result']=='avoided' and
                   any(e['start']<=d['frame']<=e['start']+6 and abs(d['observation'][0])>=100
                       for d in episode['decisions']) for e in episode['encounter_events']):
                categories.add('high-speed avoidance')
            if any(e['result']=='avoided' and e.get('maneuver')=='detour' for e in episode['encounter_events']):
                categories.add('intersection avoidance')
        if i in (0,1) or categories-retained or (motion and analysis['stuck']):
            key=f'{name}-{mode}-{i:03}'
            row['recording']=key
            write_episode(out/'episodes'/f'{key}.json.gz',episode)
            retained.update(categories)

    task=dict(group['task'],schema=config['task']['schema'])
    result=ppo_evaluation(agent,task,config,'independent',cases=cases,
                          stochastic=mode=='stochastic',record=record,action_seed=action_seed)
    count=len(cases)
    survived=sum(row['outcome']=='timeout' for row in result['cases'])
    result.update(survived=survived,scenarios=count,survival_ci95=wilson_interval(survived,count),
                  horizon_seconds=group['task']['horizon']/60,action_seed=action_seed if mode=='stochastic' else None)
    return result


def matched_gameplay(args):
    if not args.output or not args.compare or args.jobs<1:
        raise ValueError('matched gameplay needs --compare NAME=CHECKPOINT, --output, and at least one job')
    paths={name:model_path(path).resolve() for name,path in comparison_models(args.compare).items()}
    data={name:read_checkpoint(path) for name,path in paths.items()}
    if any(row['format']!=PPO_FORMAT or row['schema']['version']!='survival-traffic-v1' for row in data.values()):
        raise ValueError('matched gameplay needs ordinary survival PPO checkpoints')
    models={name:dict(path=str(path),sha256=sha256(path.read_bytes()).hexdigest()) for name,path in paths.items()}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'episodes').mkdir(exist_ok=True)
    manifest_path=args.output/'configuration.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        known={name:entry['sha256'] for name,entry in manifest['models'].items()}
        requested={name:entry['sha256'] for name,entry in models.items()}
        if (manifest.get('purpose')!='matched-gameplay' or known!=requested
                or manifest['action_seed']!=args.action_seed or args.benchmark_seed not in (None,manifest['benchmark_seed'])):
            raise ValueError('matched benchmark belongs to different frozen checkpoints or seeds')
    else:
        seed=secrets.randbits(64) if args.benchmark_seed is None else args.benchmark_seed
        rng=random.Random(seed)
        used=excluded_cities(args.exclude_manifest).union(TRAIN_CITIES,VALID_CITIES,LEGACY_TEST_CITIES,NEW_TEST_CITIES,
                      *(row['config'].get('train_cities',()) for row in data.values()))
        task=load_run_config(PPO_CONFIG,4)['task']
        cooldown=next(iter(data.values()))['config']['task'].get('movement_revisit_frames',2700)
        groups={}
        cities=[]
        for seconds,count in ((60,100),(120,100),(300,30)):
            settings=dict(task,horizon=seconds*60,movement_revisit_frames=cooldown)
            cases=new_scenarios(settings,rng,count,used)
            cities.extend(case.spawn.seed for case in cases)
            groups[f'full-{seconds}s']=dict(task=settings,cases=[asdict(case) for case in cases])
        manifest=dict(purpose='matched-gameplay',models=models,benchmark_seed=seed,action_seed=args.action_seed,
                      observation=next(iter(data.values()))['schema'],train_cities=[],validation_cities=[],
                      test_cities=cities,groups=groups)
        write_json(manifest_path,manifest)
    file=args.output/'held_out.json'
    results=json.loads(file.read_text()) if file.exists() else {}
    modes=('deterministic','stochastic') if args.inference=='both' else (args.inference,)
    tasks=[(model,name,group,mode) for name,group in manifest['groups'].items() for model in paths for mode in modes
           if mode not in results.get(model,{}).get(name,{})]
    tasks.sort(key=lambda t:len(t[2]['cases'])*t[2]['task']['horizon'],reverse=True)
    if not tasks:
        return
    with ProcessPoolExecutor(max_workers=min(args.jobs,len(tasks))) as pool:
        pending={pool.submit(evaluate_independent_group,paths[model],args.output,f'{model}-{name}',group,mode,
                             args.action_seed,motion=True):(model,name,mode) for model,name,group,mode in tasks}
        for future in as_completed(pending):
            model,name,mode=pending[future]
            result=future.result()
            results.setdefault(model,{}).setdefault(name,{})[mode]=result
            write_json(file,results)
            print(f'{model} {name} {mode}: {result["survived"]}/{result["scenarios"]} survived',flush=True)


def evaluate_recovery_group(path, out, name, mode, cases, action_seed):
    torch.set_num_threads(1)
    data=read_checkpoint(path)
    cfg=data['config']
    agent=agent_from_checkpoint(data,cfg)
    rows=[]
    for i,case in cases:
        rng=torch.Generator().manual_seed(action_seed+i)
        policy=lambda obs:agent.choose(obs,stochastic=mode=='stochastic',rng=rng)
        episode=recovery_episode(case,policy,repeat=cfg['task']['action_repeat'])
        detection=analyze_motion(episode)
        episode['detected_obstructions']=detection['stuck']
        key=f'{name}-{mode}-{i:03}'
        row=episode['summary']
        row.update(recording=key,case_index=i,city=case['seed'],
                   detection_delay=detection['stuck'][0]['trigger']/60 if detection['stuck'] else None)
        write_episode(out/'episodes'/f'{key}.json.gz',episode)
        rows.append(row)
    return rows


def recovery_benchmark(args):
    if not args.output or not args.compare or args.jobs<1:
        raise ValueError('recovery diagnostics need --compare NAME=CHECKPOINT, --output, and at least one job')
    if args.recovery_count<1 or (args.building_face_count is not None and args.building_face_count<1) or not 0<=args.near_obstruction_fraction<=1:
        raise ValueError('recovery needs a positive case count and near-obstruction fraction in [0, 1]')
    paths={name:model_path(path).resolve() for name,path in comparison_models(args.compare).items()}
    checkpoints={name:read_checkpoint(path) for name,path in paths.items()}
    if any(row['format']!=PPO_FORMAT or row['schema']['version']!='survival-traffic-v1' for row in checkpoints.values()):
        raise ValueError('recovery diagnostics need ordinary survival PPO checkpoints')
    models={name:dict(path=str(path),sha256=sha256(path.read_bytes()).hexdigest()) for name,path in paths.items()}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'episodes').mkdir(exist_ok=True)
    manifest_path=args.output/'configuration.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if (manifest.get('purpose')!='post-contact-recovery' or manifest['action_seed']!=args.action_seed
                or args.benchmark_seed not in (None,manifest['benchmark_seed'])
                or any(manifest['models'].get(k,v)['sha256']!=v['sha256'] for k,v in models.items())):
            raise ValueError('recovery suite belongs to different checkpoints or sampling seeds')
    else:
        seed=secrets.randbits(64) if args.benchmark_seed is None else args.benchmark_seed
        rng=random.Random(seed)
        used=excluded_cities(args.exclude_manifest).union(TRAIN_CITIES,VALID_CITIES,LEGACY_TEST_CITIES,NEW_TEST_CITIES,
                         *(row['config'].get('train_cities',()) for row in checkpoints.values()))
        with ProcessPoolExecutor(max_workers=min(args.jobs,len(RECOVERY_CAUSES))) as pool:
            batches=[pool.submit(certified_cases,cause,rng.getrandbits(64),used,
                                 args.building_face_count if cause=='building obstruction' and args.building_face_count is not None
                                 else args.recovery_count,near_fraction=args.near_obstruction_fraction) for cause in RECOVERY_CAUSES]
            cases=[case for batch in batches for case in batch.result()]
        cities=[case['seed'] for case in cases]
        if len(set(cities))!=len(cities):
            raise ValueError('duplicate recovery case cities, choose a different benchmark seed')
        manifest=dict(purpose='post-contact-recovery',models={},benchmark_seed=seed,action_seed=args.action_seed,
                      observation=next(iter(checkpoints.values()))['schema'],train_cities=[],validation_cities=[],
                      test_cities=cities,cases=cases)
    manifest['models'].update(models)
    write_json(manifest_path,manifest)
    file=args.output/'held_out.json'
    results=json.loads(file.read_text()) if file.exists() else {}
    modes=('deterministic','stochastic') if args.inference=='both' else (args.inference,)
    cases=list(enumerate(manifest['cases']))
    tasks=[(name,mode,start,cases[start:start+10]) for name in paths for mode in modes
           for start in range(0,len(cases),10) if str(start) not in results.get(name,{}).get(mode,{})]
    if not tasks:
        return
    with ProcessPoolExecutor(max_workers=min(args.jobs,len(tasks))) as pool:
        pending={pool.submit(evaluate_recovery_group,paths[name],args.output,name,mode,group,args.action_seed):
                 (name,mode,start) for name,mode,start,group in tasks}
        for future in as_completed(pending):
            name,mode,start=pending[future]
            rows=future.result()
            results.setdefault(name,{}).setdefault(mode,{})[str(start)]=dict(cases=rows)
            write_json(file,results)
            print(f'{name} {mode} {rows[0]["behavior"]}: {sum(r["recovered"] for r in rows)}/{len(rows)} recovered',
                  flush=True)


def independent(args):
    if not args.output or args.compare or args.stage or args.preset or args.jobs<1:
        raise ValueError('independent PPO evaluation needs --output, a frozen --model, and at least one job')
    path=model_path(args.model).resolve()
    data=read_checkpoint(path)
    if data['format']!=PPO_FORMAT or data['schema']['version']!='survival-traffic-v1':
        raise ValueError('independent gameplay evaluation needs an ordinary survival PPO checkpoint')
    digest=sha256(path.read_bytes()).hexdigest()
    manifest_path=args.output/'configuration.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest.get('checkpoint_sha256')!=digest or (args.benchmark_seed is not None
                and manifest.get('benchmark_seed')!=args.benchmark_seed) or manifest.get('action_seed',91_397)!=args.action_seed:
            raise ValueError('the benchmark directory belongs to a different frozen model or sampling seed')
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        (args.output/'episodes').mkdir()
        seed=secrets.randbits(64) if args.benchmark_seed is None else args.benchmark_seed
        manifest=independent_manifest(data,digest,seed,excluded_cities(args.exclude_manifest))
        manifest['action_seed']=args.action_seed
        write_json(manifest_path,manifest)
    result_path=args.output/'held_out.json'
    results=json.loads(result_path.read_text()) if result_path.exists() else {}
    modes=('deterministic','stochastic') if args.inference=='both' else (args.inference,)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending={pool.submit(evaluate_independent_group,path,args.output,name,group,mode,args.action_seed):(name,mode)
                 for name,group in manifest['groups'].items() for mode in modes
                 if mode not in results.get(name,{})}
        for future in as_completed(pending):
            name,mode=pending[future]
            result=future.result()
            results.setdefault(name,{})[mode]=result
            write_json(result_path,results)
            print(json.dumps(dict(task=name,inference=mode,survived=result['survived'],scenarios=result['scenarios'],
                                  survival_ci95=result['survival_ci95'],summary=result['summary'])),flush=True)


def excluded_cities(manifests):
    used=set()
    for path in manifests:
        manifest=json.loads(path.read_text())
        for key in ('test_cities','validation_cities','train_cities'):
            used.update(manifest.get(key,()))
    return used


@contextmanager
def gameplay_results_lock(path):
    import fcntl
    with (path/'.gameplay-validation.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield


def gameplay_validation(args):
    if not args.output or not args.compare or args.jobs<1:
        raise ValueError('gameplay validation needs --compare NAME=CHECKPOINT, --output, and at least one job')
    paths={name:model_path(path) for name,path in comparison_models(args.compare).items()}
    models={name:dict(path=str(Path(path)),sha256=sha256(Path(path).read_bytes()).hexdigest())
            for name,path in paths.items()}
    args.output.mkdir(parents=True,exist_ok=True)
    with gameplay_results_lock(args.output):
        manifest_path=args.output/'configuration.json'
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text())
            if (manifest.get('purpose')!='gameplay-validation' or args.benchmark_seed not in (None,manifest['benchmark_seed'])
                    or any(manifest['models'].get(k,v)['sha256']!=v['sha256'] for k,v in models.items())):
                raise ValueError('use a fresh output for different scenario seeds or weights')
        else:
            (args.output/'episodes').mkdir(exist_ok=True)
            seed=secrets.randbits(64) if args.benchmark_seed is None else args.benchmark_seed
            task=dict(load_run_config(PPO_CONFIG,4)['task'],movement_revisit_frames=2700)
            used=set(TRAIN_CITIES+VALID_CITIES+LEGACY_TEST_CITIES+NEW_TEST_CITIES).union(excluded_cities(args.exclude_manifest))
            cases=new_scenarios(task,random.Random(seed),50,used)
            manifest=dict(purpose='gameplay-validation',benchmark_seed=seed,models={},
                          observation=observation_schema(task['schema']),train_cities=[],validation_cities=[],
                          test_cities=[case.spawn.seed for case in cases],group=dict(task=task,cases=[asdict(case) for case in cases]))
        for name,model in models.items():
            manifest['models'].setdefault(name,model)
        write_json(manifest_path,manifest)
    result_path=args.output/'held_out.json'
    results=json.loads(result_path.read_text()) if result_path.exists() else {}
    modes=('deterministic','stochastic') if args.inference=='both' else (args.inference,)
    work=[(name,path,mode,mode if mode=='deterministic' else f'stochastic-{args.action_seed}')
          for name,path in paths.items() for mode in modes]
    work=[job for job in work if job[3] not in results.get(job[0],{})]
    if not work:
        return
    with ProcessPoolExecutor(max_workers=min(args.jobs,len(work))) as pool:
        pending={pool.submit(evaluate_independent_group,path,args.output,name if mode=='deterministic' else f'{name}-{args.action_seed}',
                             manifest['group'],mode,args.action_seed):(name,key) for name,path,mode,key in work}
        for future in as_completed(pending):
            name,key=pending[future]
            result=future.result()
            with gameplay_results_lock(args.output):
                results=json.loads(result_path.read_text()) if result_path.exists() else {}
                results.setdefault(name,{})[key]=result
                write_json(result_path,results)
            print(f'{name} {key}: {result["survived"]}/{result["scenarios"]} survived',flush=True)


def comparison_models(specs):
    models={}
    for spec in specs:
        name,separator,value=spec.partition('=')
        if not separator or not re.fullmatch(r'[a-z0-9-]+',name) or name in models:
            raise ValueError('comparison policies need unique lowercase NAME=CHECKPOINT arguments')
        models[name]=value
    return models


def replay_moving_collision(path, task, case, mode, seed, expected, output):
    torch.set_num_threads(1)
    data=read_checkpoint(path)
    config=data['config']
    agent=agent_from_checkpoint(data,config)
    rng=torch.Generator().manual_seed(seed or 0)
    episode,contacts=audit_moving_collision(Environment(dict(task,schema=config['task']['schema'])),from_dict(case),
                                            lambda obs:agent.choose(obs,stochastic=mode!='deterministic',rng=rng),
                                            gamma=config['agent']['gamma'])
    if not contacts or any(episode['summary'][key]!=expected[key] for key in ('frames','collision_kind')) or (
            {str(k):v for k,v in episode['summary']['action_counts'].items()}!=expected['action_counts']):
        raise ValueError(f'audited replay diverged from the recorded outcome for {output.stem}')
    episode['summary']['recording']=output.name.removesuffix('.json.gz')
    episode['contact_audit']=contacts
    write_episode(output,episode)
    return dict(spawn=episode['spawn'],summary=episode['summary'],contacts=contacts)


def audit_gameplay_validation(args):
    if args.suite!='gameplay-validation' or not args.output or args.jobs<1:
        raise ValueError('collision audit needs an existing --suite gameplay-validation output and at least one job')
    manifest=json.loads((args.output/'configuration.json').read_text())
    validated=json.loads((args.output/'held_out.json').read_text())
    results_path=args.output/'collision-audit.json'
    audit=json.loads(results_path.read_text()) if results_path.exists() else {}
    group=manifest['group']
    work=[]
    for name in args.audit:
        model=manifest['models'][name]
        path=resolve_path(model['path'])
        if sha256(path.read_bytes()).hexdigest()!=model['sha256']:
            raise ValueError(f'checkpoint changed since gameplay validation: {name}')
        for mode,result in validated[name].items():
            for i,row in enumerate(result['cases']):
                if 'moving_vehicle' in (row['collision_kind'] or ''):
                    key=f'audit-{name}-{mode}-{i:03}'
                    if key not in audit:
                        seed=result['action_seed']
                        work.append((key,path,group['cases'][i],mode,None if seed is None else seed+i,row))
    if not work:
        return
    with ProcessPoolExecutor(max_workers=min(args.jobs,len(work))) as pool:
        pending={pool.submit(replay_moving_collision,path,group['task'],case,mode,seed,row,
                             args.output/'episodes'/f'{key}.json.gz'):key for key,path,case,mode,seed,row in work}
        for future in as_completed(pending):
            key=pending[future]
            audit[key]=future.result()
            write_json(results_path,audit)
            print(f'{key}: {audit[key]["contacts"][0]["vehicle"]}',flush=True)


def compare(args):
    """Use identical starts and objectives when benchmarking PPO and DQN checkpoints."""
    run_settings={'clear':(1,None),'focused':(2,'conflict-focus'),'parked':(2,None),
                  'moving':(3,'moving-pilot'),'full':(4,None)}
    models=comparison_models(args.compare)
    if args.suite=='diagnostic':
        raise ValueError('use validation, original or fresh for a shared comparison')
    if args.output:
        (args.output/'episodes').mkdir(parents=True,exist_ok=True)
        manifest=args.output/'configuration.json'
        previous=json.loads(manifest.read_text()) if manifest.is_file() else {}
        old_models=previous.get('models',{})
        if previous.get('suite',args.suite)!=args.suite or any(old_models.get(k,v)!=v for k,v in models.items()):
            raise ValueError('use a fresh output for a different suite or model assignment')
        write_json(manifest,dict(observation=observation_schema(FOCUS_SCHEMA),
                   train_cities=[],validation_cities=VALID_CITIES,test_cities=LEGACY_TEST_CITIES+NEW_TEST_CITIES,
                   models={**old_models,**models},
                   benchmark_tasks=list(dict.fromkeys([*previous.get('benchmark_tasks',[]),*args.tasks])),suite=args.suite))
    results={}
    results_path=args.output/'held_out.json' if args.output else None
    if results_path and results_path.is_file():
        results=json.loads(results_path.read_text())
    for name,value in models.items():
        data=read_checkpoint(value)
        is_ppo=data['format']==PPO_FORMAT
        native=(data['config'] if is_ppo else load_run_config(
            CONFIG,2 if data['schema']['version']=='survival-parked-v1' else 1))
        agent=agent_from_checkpoint(data,native)
        width=len(agent.scales)
        def select(obs):
            fitted=obs[:width]+(0.,)*max(0,width-len(obs))
            return agent.choose(fitted)
        outcomes=results.setdefault(name,{})
        for task in args.tasks:
            if task in outcomes:
                continue
            stage,preset=run_settings[task]
            cfg=load_run_config(PPO_CONFIG,stage,preset)
            cfg['task']['movement_revisit_frames']=2700
            recorded=set()
            def record(i,episode):
                if args.output and (i in (0,1,8) or episode['summary']['outcome'] not in recorded):
                    key=f'{name}-{task}-{i:02}'
                    episode['summary']['recording']=key
                    write_episode(args.output/'episodes'/f'{key}.json.gz',episode)
                    recorded.add(episode['summary']['outcome'])
            result=ppo_evaluation(agent,cfg['task'],cfg,args.suite,policy=select,record=record)
            outcomes[task]=result
            if results_path:
                write_json(results_path,results)
            print(json.dumps(dict(policy=name,task=task,summary=result['summary'],gates=result['gates'])),flush=True)


# --- Appendix. Resolved training configurations ---
# Source: rl/experiments/<run>/configuration.json

HISTORICAL_TRAINING_CONFIGS_JSON = {

    'ppo-8224-stage-1': r'''
{
  "stage": 1,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "traffic-free survival",
    "mode": "clear"
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": null
}
''',

    'ppo-8224-stage-1-retry': r'''
{
  "stage": 1,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "traffic-free survival",
    "mode": "clear",
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": null
}
''',

    'ppo-8224-stage-2': r'''
{
  "stage": 2,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "stationary obstacle avoidance",
    "mode": "parked",
    "parked_density": 12,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/experiments/ppo-8224-stage-1-retry/best.pt"
}
''',

    'ppo-8224-stage-2-practice': r'''
{
  "stage": 2,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "stationary obstacle avoidance",
    "mode": "parked",
    "parked_density": 12,
    "practice_densities": [
      1,
      3,
      6,
      12
    ],
    "practice_clear_fraction": 0.25,
    "diagnostic_episodes": 18,
    "practice_gates": {
      "survival": 0.8,
      "with_encounter": 0.5,
      "avoidance": 0.65,
      "pass_or_detour": 0.4,
      "parking_max": 0.15,
      "local_max": 0.15
    },
    "obstacle_curriculum": true,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/models/ppo/ppo-8224-stage-1.pt"
}
''',

    'ppo-8224-stage-2-practice-cost2': r'''
{
  "stage": 2,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "stationary obstacle avoidance",
    "mode": "parked",
    "parked_density": 12,
    "practice_densities": [
      1,
      3,
      6,
      12
    ],
    "practice_clear_fraction": 0.25,
    "diagnostic_episodes": 18,
    "practice_gates": {
      "survival": 0.8,
      "with_encounter": 0.5,
      "avoidance": 0.65,
      "pass_or_detour": 0.4,
      "parking_max": 0.15,
      "local_max": 0.15
    },
    "obstacle_curriculum": true,
    "collision_penalty": -2,
    "validation_collision_penalty": -8,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/models/ppo/ppo-8224-stage-1.pt"
}
''',

    'ppo-8224-stage-2-practice-zero': r'''
{
  "stage": 2,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "stationary obstacle avoidance",
    "mode": "parked",
    "parked_density": 12,
    "practice_densities": [
      1,
      3,
      6,
      12
    ],
    "practice_clear_fraction": 0.25,
    "diagnostic_episodes": 18,
    "practice_gates": {
      "survival": 0.8,
      "with_encounter": 0.5,
      "avoidance": 0.65,
      "pass_or_detour": 0.4,
      "parking_max": 0.15,
      "local_max": 0.15
    },
    "obstacle_curriculum": true,
    "zero_vehicle_transfer": true,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/models/ppo/ppo-8224-stage-1.pt"
}
''',

    'ppo-8224-stage-2-retry': r'''
{
  "stage": 2,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "stationary obstacle avoidance",
    "mode": "parked",
    "parked_density": 12,
    "movement_revisit_frames": 2700,
    "training_near_obstacle_offset": [
      25,
      34
    ]
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/experiments/ppo-8224-stage-1-retry/best.pt"
}
''',

    'ppo-9199-stage-1': r'''
{
  "stage": 1,
  "seed": 9199,
  "decisions": 200000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "traffic-free survival",
    "mode": "clear",
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": null
}
''',

    'ppo-9199-stage-2-practice': r'''
{
  "stage": 2,
  "seed": 9199,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "stationary obstacle avoidance",
    "mode": "parked",
    "parked_density": 12,
    "practice_densities": [
      1,
      3,
      6,
      12
    ],
    "practice_clear_fraction": 0.25,
    "diagnostic_episodes": 18,
    "practice_gates": {
      "survival": 0.8,
      "with_encounter": 0.5,
      "avoidance": 0.65,
      "pass_or_detour": 0.4,
      "parking_max": 0.15,
      "local_max": 0.15
    },
    "obstacle_curriculum": true,
    "zero_vehicle_transfer": true,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/models/ppo/ppo-9199-stage-1.pt"
}
''',

    'ppo-final-a-8224': r'''
{
  "stage": 2,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-focus-v1",
    "action_repeat": 6,
    "horizon": 540,
    "reward": "conflict",
    "name": "stationary obstacle avoidance",
    "mode": "parked",
    "parked_density": 12,
    "practice_densities": [
      1,
      3,
      6,
      12
    ],
    "practice_clear_fraction": 0.25,
    "diagnostic_episodes": 18,
    "practice_gates": {
      "survival": 0.8,
      "with_encounter": 0.5,
      "avoidance": 0.65,
      "pass_or_detour": 0.4,
      "parking_max": 0.15,
      "local_max": 0.15
    },
    "focus_cases": 24,
    "focus_gates": {
      "success": 0.8,
      "collision_max": 0.1,
      "side_success": 0.75
    },
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "observation": {
    "version": "survival-traffic-focus-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right",
      "focus_time_left",
      "focus_recovery_type",
      "focus_recovery_time",
      "focus_recovery_distance",
      "focus_road_lateral_offset"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      1.0,
      1.0,
      1.0,
      44.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/models/ppo/ppo-8224-stage-1.pt"
}
''',

    'ppo-final-a-9199': r'''
{
  "stage": 2,
  "seed": 9199,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-focus-v1",
    "action_repeat": 6,
    "horizon": 540,
    "reward": "conflict",
    "name": "stationary obstacle avoidance",
    "mode": "parked",
    "parked_density": 12,
    "practice_densities": [
      1,
      3,
      6,
      12
    ],
    "practice_clear_fraction": 0.25,
    "diagnostic_episodes": 18,
    "practice_gates": {
      "survival": 0.8,
      "with_encounter": 0.5,
      "avoidance": 0.65,
      "pass_or_detour": 0.4,
      "parking_max": 0.15,
      "local_max": 0.15
    },
    "focus_cases": 24,
    "focus_gates": {
      "success": 0.8,
      "collision_max": 0.1,
      "side_success": 0.75
    },
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "observation": {
    "version": "survival-traffic-focus-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right",
      "focus_time_left",
      "focus_recovery_type",
      "focus_recovery_time",
      "focus_recovery_distance",
      "focus_road_lateral_offset"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      1.0,
      1.0,
      1.0,
      44.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/models/ppo/ppo-9199-stage-1.pt"
}
''',

    'ppo-final-a-9199-survival': r'''
{
  "stage": 2,
  "seed": 9199,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "stationary obstacle avoidance",
    "mode": "parked",
    "parked_density": 12,
    "practice_densities": [
      1,
      3,
      6,
      12
    ],
    "practice_clear_fraction": 0.25,
    "diagnostic_episodes": 18,
    "practice_gates": {
      "survival": 0.8,
      "with_encounter": 0.5,
      "avoidance": 0.65,
      "pass_or_detour": 0.4,
      "parking_max": 0.15,
      "local_max": 0.15
    },
    "avoidance_extension": true,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "Freeway-Drift/experiments/ppo-final-a-9199/best.pt"
}
''',

    'ppo-final-b-8224': r'''
{
  "stage": 3,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "moving traffic avoidance",
    "mode": "moving",
    "traffic_limit": 10,
    "transfer_from_stage": 1,
    "avoidance_extension": true,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "retention_stages": [
    1
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/models/ppo/ppo-8224-stage-1.pt"
}
''',

    'ppo-final-b-8224-stage-4': r'''
{
  "stage": 4,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "full gameplay survival",
    "mode": "full",
    "default_start_fraction": 0.5,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    }
  ],
  "retention_stages": [
    1,
    3
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "Freeway-Drift/experiments/ppo-final-b-8224/best.pt"
}
''',

    'ppo-final-b-9199': r'''
{
  "stage": 3,
  "seed": 9199,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "moving traffic avoidance",
    "mode": "moving",
    "traffic_limit": 10,
    "transfer_from_stage": 1,
    "avoidance_extension": true,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    }
  ],
  "retention_stages": [
    1
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/models/ppo/ppo-9199-stage-1.pt"
}
''',

    'ppo-gameplay-baseline': r'''
{
  "stage": 4,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "full gameplay survival",
    "mode": "full",
    "default_start_fraction": 0.5,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    }
  ],
  "retention_stages": [
    1,
    3
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "Freeway-Drift/experiments/ppo-final-b-8224/best.pt"
}
''',

    'ppo-gameplay-mixed': r'''
{
  "stage": 4,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 10000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "full gameplay survival",
    "mode": "full",
    "default_start_fraction": 0.5,
    "training_mix": {
      "full": 60,
      "moving": 25,
      "clear": 10,
      "parked": 5
    },
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0001,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 100000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    }
  ],
  "retention_stages": [
    1,
    3
  ],
  "training_tasks": {
    "clear": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    "moving": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    },
    "parked": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "stationary obstacle avoidance",
      "mode": "parked",
      "parked_density": 12,
      "practice_densities": [
        1,
        3,
        6,
        12
      ],
      "practice_clear_fraction": 0.25,
      "diagnostic_episodes": 18,
      "practice_gates": {
        "survival": 0.8,
        "with_encounter": 0.5,
        "avoidance": 0.65,
        "pass_or_detour": 0.4,
        "parking_max": 0.15,
        "local_max": 0.15
      },
      "movement_revisit_frames": 2700
    },
    "full": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "full gameplay survival",
      "mode": "full",
      "default_start_fraction": 0.5,
      "training_mix": {
        "full": 60,
        "moving": 25,
        "clear": 10,
        "parked": 5
      },
      "movement_revisit_frames": 2700
    }
  },
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "Freeway-Drift/experiments/ppo-final-b-8224/best-080000.pt"
}
''',

    'ppo-gameplay-mixed-lr3': r'''
{
  "stage": 4,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 10000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "full gameplay survival",
    "mode": "full",
    "default_start_fraction": 0.5,
    "training_mix": {
      "full": 60,
      "moving": 25,
      "clear": 10,
      "parked": 5
    },
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 100000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    }
  ],
  "retention_stages": [
    1,
    3
  ],
  "training_tasks": {
    "clear": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    "moving": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    },
    "parked": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "stationary obstacle avoidance",
      "mode": "parked",
      "parked_density": 12,
      "practice_densities": [
        1,
        3,
        6,
        12
      ],
      "practice_clear_fraction": 0.25,
      "diagnostic_episodes": 18,
      "practice_gates": {
        "survival": 0.8,
        "with_encounter": 0.5,
        "avoidance": 0.65,
        "pass_or_detour": 0.4,
        "parking_max": 0.15,
        "local_max": 0.15
      },
      "movement_revisit_frames": 2700
    },
    "full": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "full gameplay survival",
      "mode": "full",
      "default_start_fraction": 0.5,
      "training_mix": {
        "full": 60,
        "moving": 25,
        "clear": 10,
        "parked": 5
      },
      "movement_revisit_frames": 2700
    }
  },
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "Freeway-Drift/experiments/ppo-final-b-8224/best-080000.pt"
}
''',

    'ppo-gameplay-mixed-retention': r'''
{
  "stage": 4,
  "seed": 8224,
  "decisions": 40000,
  "validate_every": 10000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "full gameplay survival",
    "mode": "full",
    "default_start_fraction": 0.5,
    "training_mix": {
      "full": 55,
      "moving": 25,
      "clear": 15,
      "parked": 5
    },
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0001,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 100000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    }
  ],
  "retention_stages": [
    1,
    3
  ],
  "training_tasks": {
    "clear": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    "moving": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    },
    "parked": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "stationary obstacle avoidance",
      "mode": "parked",
      "parked_density": 12,
      "practice_densities": [
        1,
        3,
        6,
        12
      ],
      "practice_clear_fraction": 0.25,
      "diagnostic_episodes": 18,
      "practice_gates": {
        "survival": 0.8,
        "with_encounter": 0.5,
        "avoidance": 0.65,
        "pass_or_detour": 0.4,
        "parking_max": 0.15,
        "local_max": 0.15
      },
      "movement_revisit_frames": 2700
    },
    "full": {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "full gameplay survival",
      "mode": "full",
      "default_start_fraction": 0.5,
      "training_mix": {
        "full": 55,
        "moving": 25,
        "clear": 15,
        "parked": 5
      },
      "movement_revisit_frames": 2700
    }
  },
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491
  ],
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "Freeway-Drift/experiments/ppo-final-b-8224/best-080000.pt"
}
''',

    'ppo-gameplay-optimization-train': r'''
{
  "stage": 4,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 20000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 3600,
    "reward": "active",
    "name": "full gameplay survival",
    "mode": "full",
    "default_start_fraction": 0.5,
    "gameplay_tuning": true,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 0.0001,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 100000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "stationary obstacle avoidance",
      "mode": "parked",
      "parked_density": 12,
      "practice_densities": [
        1,
        3,
        6,
        12
      ],
      "practice_clear_fraction": 0.25,
      "diagnostic_episodes": 18,
      "practice_gates": {
        "survival": 0.8,
        "with_encounter": 0.5,
        "avoidance": 0.65,
        "pass_or_detour": 0.4,
        "parking_max": 0.15,
        "local_max": 0.15
      },
      "movement_revisit_frames": 2700
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    }
  ],
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491,
    2333053796,
    3464363981,
    402160885,
    2402246420,
    1898773420,
    3001000148,
    3668612461,
    3448293846,
    2655708754,
    263461155,
    878793903,
    101550726,
    1375255187,
    3193974194,
    538838286,
    1701821478,
    2343423365
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "Freeway-Drift/experiments/ppo-gameplay-mixed/policy-100000.pt"
}
''',

    'ppo-gameplay-refinement': r'''
{
  "stage": 4,
  "seed": 8224,
  "decisions": 100000,
  "validate_every": 10000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 7200,
    "reward": "active",
    "name": "full gameplay survival",
    "mode": "full",
    "default_start_fraction": 0.5,
    "gameplay_tuning": true,
    "movement_revisit_frames": 2700
  },
  "agent": {
    "lr": 5e-05,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 300000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear",
      "movement_revisit_frames": 2700
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "stationary obstacle avoidance",
      "mode": "parked",
      "parked_density": 12,
      "practice_densities": [
        1,
        3,
        6,
        12
      ],
      "practice_clear_fraction": 0.25,
      "diagnostic_episodes": 18,
      "practice_gates": {
        "survival": 0.8,
        "with_encounter": 0.5,
        "avoidance": 0.65,
        "pass_or_detour": 0.4,
        "parking_max": 0.15,
        "local_max": 0.15
      },
      "movement_revisit_frames": 2700
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10,
      "movement_revisit_frames": 2700
    }
  ],
  "train_cities": [
    8224,
    8291,
    8411,
    8423,
    8461,
    8477,
    8491,
    2333053796,
    3464363981,
    402160885,
    2402246420,
    1898773420,
    3001000148,
    3668612461,
    3448293846,
    2655708754,
    263461155,
    878793903,
    101550726,
    1375255187,
    3193974194,
    538838286,
    1701821478,
    2343423365,
    3779245369,
    1445519814,
    2150719424,
    4013735166,
    2227883980,
    1351578613,
    2800929802,
    2461217099,
    2993256100,
    1937391474,
    4147447499,
    1225457895,
    3937836922,
    3604330168,
    1864658144,
    2125819710
  ],
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "validation_cities": [
    8407,
    8501,
    8537
  ],
  "test_cities": [
    8513,
    8719,
    8831,
    8877,
    8933,
    9017
  ],
  "initialized_from": "Freeway-Drift/models/ppo/best-gameplay.pt"
}
''',

    'ppo-recovery-refined': r'''
{
  "stage": 4,
  "seed": 8224,
  "decisions": 30000,
  "validate_every": 5000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 720,
    "reward": "active",
    "name": "full gameplay survival",
    "mode": "full",
    "default_start_fraction": 0.5,
    "specialized_recovery": true
  },
  "agent": {
    "lr": 5e-05,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 30000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear"
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "stationary obstacle avoidance",
      "mode": "parked",
      "parked_density": 12,
      "practice_densities": [
        1,
        3,
        6,
        12
      ],
      "practice_clear_fraction": 0.25,
      "diagnostic_episodes": 18,
      "practice_gates": {
        "survival": 0.8,
        "with_encounter": 0.5,
        "avoidance": 0.65,
        "pass_or_detour": 0.4,
        "parking_max": 0.15,
        "local_max": 0.15
      }
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10
    }
  ],
  "recovery_retention_margin": 0.05,
  "recovery_wall_gain": 0.1,
  "training_mix": {
    "building obstruction": 40,
    "building corner": 20,
    "map boundary": 15,
    "stationary vehicle": 10,
    "moving vehicle": 10,
    "multiple surrounding obstacles": 5
  },
  "recovery_bank_sha256": "4cd3066d4e9b45b75d5ae20b59ece2ba9c80a4190a305b00440a8c3506a60120",
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/rl/models/ppo/recovery.pt",
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    1528424610,
    4282965058,
    704211945,
    3507088438,
    716242639,
    3182544507,
    1041846580,
    3460065791,
    3183374850,
    2042015887,
    1652464069,
    522945961,
    645431961,
    3356449714,
    1423301301,
    3406568545,
    3805808945,
    2220676689,
    1832717601,
    741770268,
    3365660568,
    3929051521,
    1447967948,
    1713243109,
    3071816760,
    533721080,
    2403349947,
    2452249946,
    3704641282,
    3252269929,
    2480563290,
    3576960559,
    2926300698,
    2272876851,
    567885947,
    3639565746,
    1223317941,
    2285692244,
    1430007786,
    1425419692,
    4132543934,
    1287465579,
    1857461259,
    3587703510,
    1356220844,
    3256046186,
    614348837,
    651142306,
    2303121492,
    3428672646,
    2175761125,
    1476253057,
    1298389726,
    903368088,
    3014584314,
    749304758,
    833557274,
    2466872771,
    701262274,
    1640954321,
    443423720,
    4036924302,
    4221596066,
    778015527,
    2088365312,
    1384603524,
    2565235470,
    4246988759,
    3554148046,
    4009281512,
    1216553207,
    3453485872,
    916118639,
    1468862145,
    333852634,
    681316475,
    837962185,
    3459522344,
    2594575505,
    804783297,
    1929026807,
    2793137399,
    2034520019,
    2874957191,
    2490219760,
    3606102524,
    3680615552,
    2342406415,
    720077133,
    866366137,
    3121488827,
    3226086535,
    4059789803,
    659328841,
    1000291257,
    17287466,
    2699694406,
    2892698899,
    4233912405,
    2191518751,
    3648986573,
    1262779967,
    2280648214,
    3733330601,
    2016624522,
    349248719,
    370947004,
    1645523406,
    2602443162,
    45922809,
    4269396478,
    3816745472,
    1283774660,
    1341024644,
    1530894085,
    2774854603,
    1843283225,
    463707464,
    1554321485,
    4145190320,
    78811431,
    584184101,
    472423325,
    1205925435,
    3119522779,
    179186252,
    700381915,
    2511526141,
    625917287,
    2451223662,
    262362537,
    2682987872,
    1710661046,
    3738660496,
    4054787796,
    2503694843,
    3266517737,
    996211460,
    878928000,
    2600191598,
    1828860513,
    1395356951,
    2120823476,
    3040867837,
    1669742030,
    1413946020,
    2315021387,
    2952026608,
    4062272981,
    1011807006,
    3563796452,
    97868873,
    3153896775,
    3526726973,
    2939712308,
    2699529068,
    2858003656,
    1937016630,
    686792637,
    877787488,
    2187036746,
    996292427,
    2706107639,
    3687688322,
    3706226875,
    2471850401,
    171231609,
    4001254658,
    1637854289,
    350644667,
    1559364464,
    2504236126,
    2702906686,
    1252656620,
    585196578,
    126064536,
    736666996,
    1855831966,
    1840498116,
    3493120862,
    1488813811,
    2678486849,
    1996910858,
    3842035961,
    953639827,
    1684562754,
    2342800307,
    470492532,
    2968692151,
    247891513,
    4264264530,
    1210310296,
    592361956,
    911847640,
    4288058855,
    2158932857,
    3871437836,
    2312970945,
    2167258991,
    216646020,
    2642403544,
    1116056250,
    2357576846,
    350894993,
    1083158382,
    4044546964,
    1004264683,
    3867938248,
    1098609269,
    1611262612,
    842820890,
    1813134743,
    1918399987,
    3164629816,
    3274096996,
    12156003,
    482195146,
    668094562,
    2509921076,
    844497546,
    1292137276,
    4242398177,
    4241416564,
    2332021579,
    3388690206,
    1673892550,
    1436271743,
    4110728385,
    951369052,
    880490609,
    1649013442,
    3215701443,
    474093461,
    739373766,
    2492605580,
    463478547,
    1229405317,
    1870400177,
    4091048977,
    2779664695,
    3358761973,
    2088944966,
    3791488710,
    487521245
  ],
  "validation_cities": [
    3885984425,
    3022316681,
    105083804,
    3975188028,
    2955234703,
    3680062291,
    1463089827,
    455622662,
    1744122898,
    3343613115,
    3919341633,
    3990073367,
    2283568819,
    3806082551,
    1051128831,
    2850690427,
    2845383848,
    1679399974,
    4049864889,
    3638896119,
    1737884683,
    1341648943,
    1305184121,
    226481443,
    3710892333,
    853069648,
    1382448485,
    2160477728,
    875850669,
    449398302,
    3320171397,
    785184933,
    1863516225,
    1146802276,
    2948659924,
    1705234355,
    2221318953,
    1019303016,
    2034683374,
    973950938,
    535850895,
    1445640914,
    4008322686,
    2667215096,
    3176657864,
    1366984520,
    1097367539,
    3089403924,
    2497364390,
    1349053742,
    3392384050,
    987394849,
    700292643,
    1314577722,
    2795645523,
    1111183045,
    3694225795,
    552042781,
    63815302,
    3942665395,
    3465426841,
    2562171239,
    1459551016,
    4040494045,
    1168221661,
    2984357010,
    3355669084,
    1165816742,
    2248891277,
    479301665,
    2730509669,
    324613571,
    1787359054,
    3967475634,
    2975734795,
    2704423055,
    3959464828,
    2893260515,
    2511736921,
    780152737,
    571667531,
    3124001444,
    4002481945,
    715798766,
    1091116889,
    250347026,
    241897087,
    1382607722,
    4050772484,
    1332592301,
    815754085,
    1751759319,
    1913879232,
    686035405,
    2148583314,
    2172458101,
    1361093427,
    2670066757,
    1689265492,
    3922107955,
    458893025,
    976314985,
    1493573570,
    3017241374,
    928999201,
    441362691,
    4013306455,
    2626393582,
    958399687,
    493106974,
    1416992044,
    1493772432,
    1415911842,
    2132546552,
    4279194517,
    1802689542,
    1141269939,
    266097937,
    609749754,
    1520580831,
    3208643243,
    1411702681,
    3879809744,
    1012590186,
    2806477424,
    1258302957,
    4147929436,
    3661177711,
    3022594345,
    2557022880,
    2494443045,
    887069523,
    2424299443,
    2925084824,
    2989849554,
    1568397102,
    922231061,
    51783673,
    927510743,
    933535101
  ],
  "test_cities": []
}
''',

    'ppo-specialized-recovery': r'''
{
  "stage": 4,
  "seed": 8224,
  "decisions": 50000,
  "validate_every": 10000,
  "task": {
    "schema": "survival-traffic-v1",
    "action_repeat": 6,
    "horizon": 720,
    "reward": "active",
    "name": "full gameplay survival",
    "mode": "full",
    "default_start_fraction": 0.5,
    "specialized_recovery": true
  },
  "agent": {
    "lr": 0.0001,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "rollout": 2048,
    "minibatch": 64,
    "epochs": 10,
    "max_grad_norm": 0.5,
    "normalize_advantage": true
  },
  "confirmation_seed": 9199,
  "maximum_decisions": 100000,
  "extension": 100000,
  "validation_episodes": 18,
  "retention_episodes": 10,
  "record_training": 300,
  "retry_movement_revisit_frames": 2700,
  "retry_near_obstacle_offset": [
    25,
    34
  ],
  "promotion": {
    "survival": 0.9,
    "moving": 0.75,
    "latter_moving": 0.7,
    "consistent_moving": 0.8,
    "stop_p90_seconds": 10.0,
    "parking_max": 0.1,
    "local_max": 0.1,
    "offroad_max": 0.15,
    "reverse_max": 0.15,
    "distance_min": 600,
    "coverage_min": 25,
    "interior_min": 0.3,
    "with_encounter_min": 0.4,
    "avoidance_min": 0.65,
    "vehicle_collision_max": 0.1
  },
  "prior_tasks": [
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "traffic-free survival",
      "mode": "clear"
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "stationary obstacle avoidance",
      "mode": "parked",
      "parked_density": 12,
      "practice_densities": [
        1,
        3,
        6,
        12
      ],
      "practice_clear_fraction": 0.25,
      "diagnostic_episodes": 18,
      "practice_gates": {
        "survival": 0.8,
        "with_encounter": 0.5,
        "avoidance": 0.65,
        "pass_or_detour": 0.4,
        "parking_max": 0.15,
        "local_max": 0.15
      }
    },
    {
      "schema": "survival-traffic-v1",
      "action_repeat": 6,
      "horizon": 3600,
      "reward": "active",
      "name": "moving traffic avoidance",
      "mode": "moving",
      "traffic_limit": 10
    }
  ],
  "recovery_bank_sha256": "77ebf94e93402d2ee2ac5d1c0a3bb33ccb21a581c0f20e74dab142605ec79960",
  "initialized_from": "/home/shrey17/Desktop/cpre-3250-lab/3250_labs/MasterFile/Project/CybE-3250-Mini-Project/Freeway-Drift/rl/models/ppo/best-gameplay.pt",
  "training_mix": {
    "building obstruction": 25,
    "building corner": 25,
    "stationary vehicle": 10,
    "moving vehicle": 10,
    "multiple surrounding obstacles": 5,
    "map boundary": 25
  },
  "observation": {
    "version": "survival-traffic-v1",
    "dtype": "float32",
    "names": [
      "velocity_forward",
      "velocity_right",
      "steering",
      "road_exit_000deg",
      "road_exit_030deg",
      "road_exit_060deg",
      "road_exit_090deg",
      "road_exit_120deg",
      "road_exit_150deg",
      "road_exit_180deg",
      "road_exit_210deg",
      "road_exit_240deg",
      "road_exit_270deg",
      "road_exit_300deg",
      "road_exit_330deg",
      "obstacle_000deg",
      "obstacle_030deg",
      "obstacle_060deg",
      "obstacle_090deg",
      "obstacle_120deg",
      "obstacle_150deg",
      "obstacle_180deg",
      "obstacle_210deg",
      "obstacle_240deg",
      "obstacle_270deg",
      "obstacle_300deg",
      "obstacle_330deg",
      "vehicle_0_presence",
      "vehicle_0_forward",
      "vehicle_0_right",
      "vehicle_0_velocity_forward",
      "vehicle_0_velocity_right",
      "vehicle_1_presence",
      "vehicle_1_forward",
      "vehicle_1_right",
      "vehicle_1_velocity_forward",
      "vehicle_1_velocity_right"
    ],
    "scales": [
      120.0,
      60.0,
      1.0,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      144,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0,
      1.0,
      144.0,
      72.0,
      120.0,
      60.0
    ],
    "angles": [
      0,
      30,
      60,
      90,
      120,
      150,
      180,
      210,
      240,
      270,
      300,
      330
    ],
    "ray_step": 3,
    "ray_range": 144,
    "obstacle": "Raster of buildings inflated by 12 world units plus map bounds",
    "road": "Positive distance to first off-road sample; negative distance to first paved sample when off-road",
    "vehicle_slots": "Two nearest active vehicles within 144 world units, ordered by distance and ID. Positions and vehicle-minus-ego velocities are in the ego frame.",
    "vehicle_dimensions": [
      32.0,
      18.0
    ]
  },
  "train_cities": [
    557982494,
    420104519,
    2974890446,
    144758537,
    3277919388,
    1130891446,
    1220023427,
    126935542,
    2796839334,
    467112544,
    1923887739,
    1642228264,
    3250715508,
    1387249099,
    1665405745,
    2239679118,
    6941195,
    1592948373,
    439940593,
    2790036073,
    4044471300,
    3588499239,
    3398495261,
    2686296635,
    3830570888,
    271827987,
    3643069104,
    2404485007,
    3854985389,
    2533261874,
    1645373063,
    1465555361,
    3838312530,
    3759542087,
    4211327965,
    1857260853,
    2620789360,
    356365324,
    225945423,
    1148418072,
    2186463266,
    3184729143,
    186763176,
    1787769845,
    214230745,
    4184193623,
    3188334231,
    2322283587,
    1837706247,
    228475168,
    2220192990,
    1861985398,
    3085662135,
    3964145051,
    137177996,
    1247344068,
    1217599443,
    2140592237,
    3061275518,
    2853754399,
    1195603537,
    844756836,
    2814308079,
    1883781878,
    1597281649,
    2494219517,
    3215291692,
    2785782952,
    2271003555,
    2329258262,
    4001942768,
    597850599,
    2863148672,
    82493585,
    4209530640,
    2212055902,
    580492499,
    3228617748,
    2329992557,
    3326235051,
    1135781812,
    1388357290,
    989998308,
    3875618821,
    3690516826,
    3320227331,
    2715802677,
    3294449312,
    1060269331,
    1588120176,
    3611428141,
    1893880349,
    1213233992,
    24126161,
    1304324566,
    221291458,
    3208951252,
    1450998400,
    283058822,
    1849657657,
    3016221248,
    1385426598,
    3397779994,
    3660267002,
    3405817063,
    1590721509,
    2477543405,
    1104519544,
    682402497,
    2801688115,
    3324782774,
    1376564913,
    718891110,
    1354969242,
    4233326380,
    2895098153,
    3843620807,
    3955643144,
    3152973500,
    3237606527,
    1658203900,
    2262236283,
    1009889696,
    1176324747,
    3676793287,
    1118785022,
    3869431744,
    1981318067,
    1961194390,
    3075834926,
    4189570694,
    2300925171,
    1694850371,
    2195145557,
    639914620,
    3341452072,
    4019892827,
    2639706085,
    3453388649,
    3627071374,
    2839176455,
    1379157602,
    267541419,
    1206248836,
    425391891,
    3009513021,
    1169388839,
    3785203827,
    938143394,
    3150796063,
    3651895863,
    2905611489,
    777689745,
    4258617649,
    3623866373,
    1808944159,
    280258592,
    1259478901,
    4275369759,
    400062541,
    2201647371,
    3398515953,
    4043859310,
    3238620828,
    1434854376,
    189083219,
    3560811206,
    278857323,
    457147911,
    757028527,
    1473350238,
    791040987,
    3514670044,
    3810125919,
    2115591132,
    2145436123,
    885286052,
    3969717805,
    4077262676,
    1777655197,
    2649711618,
    3040839629,
    4117577933,
    691665344,
    2241749892,
    3106831698,
    3547206995,
    2708837880,
    3294613405,
    3807001032,
    3446556864,
    414631398,
    3619818137,
    2327182114,
    2909417769,
    1937635809,
    820799793,
    954182375,
    1852896150,
    3319501902,
    2695291026,
    154025976,
    2080505183,
    1945221890,
    3914321264,
    1345195753,
    1259176898,
    3721695989,
    76516515,
    2619686389,
    3240400649,
    2156255556,
    923925334,
    992621262,
    701904062,
    2079753345,
    1313442187,
    4005929163,
    372141157,
    436997683,
    1338872430,
    1428300727,
    3489896155,
    580303089,
    1105503478,
    4190447151,
    1076333590,
    2064605365,
    1245507025,
    3174776211,
    422076851,
    3372272620,
    3246048007,
    2076288810,
    1082309118,
    1527336079,
    4097709877,
    3819373201,
    2997038106,
    1005922434,
    1040129508,
    1048307464,
    3886507037,
    32439671,
    3898150499,
    2735085995,
    2847328648,
    1040788626,
    4051565905,
    4003531165,
    1333755114,
    2751480448,
    3177125884,
    2698029716,
    1084642433,
    1019111915,
    3430371706,
    3324907725,
    554550816,
    984816972,
    3909862363,
    3384998611,
    867268862,
    1183313702,
    1892058225,
    4140244508,
    1392903377,
    2214507068,
    3105428059,
    905953882,
    3664714252,
    265259693,
    3550011360,
    429266968,
    1601338651,
    555568349,
    999074164,
    3107996294,
    3344884794,
    3252161675
  ],
  "validation_cities": [
    1845483883,
    4250035535,
    2049207507,
    4279731169,
    3093457758,
    335738293,
    2417543961,
    2934461144,
    86290441,
    3123261956,
    2138088036,
    2870831060,
    1811575475,
    3928235028,
    2526924484,
    797935039,
    3185213469,
    2255210525,
    3013736310,
    2855940311,
    1817274619,
    2101352670,
    1400620268,
    3305537844,
    2027589927,
    3494811590,
    2370990033,
    151256859,
    3611766822,
    2223773708,
    2733814566,
    1409490227,
    1183610885,
    96342188,
    2698404291,
    2356612961,
    3424617517,
    3594880864,
    3723256033,
    3620933892,
    1538201703,
    3254742737,
    1273498446,
    3672129522,
    1495822615,
    20544357,
    3893035312,
    4035667691,
    763023704,
    1688183130,
    707245718,
    128231191,
    2650963908,
    4128171659,
    1253839021,
    665110630,
    3565441520,
    2161555546,
    231525966,
    1202707703
  ],
  "test_cities": []
}
''',

}
