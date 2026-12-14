"""Deterministic scenario sampling and frozen validation starts."""

from dataclasses import dataclass, replace
import math
import random

from game.simulation import ROAD
from game.city import on_city_road
from .environment import ACTIONS, ParkedCar, ParkedWorld, Spawn, geometry, place_car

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
        # Verify a wide static paved corridor on the opposite side of the obstacle.
        # This is geometry validation only, and creates no reference path for the agent.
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
            # Sample roadside obstructions on ordinary roads. No route or driver is supplied.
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
