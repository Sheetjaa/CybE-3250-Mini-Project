"""Deployment sensor layout and the original nine game actions."""
from functools import lru_cache
from math import cos, sin

import numpy as np

from simulation import Action, World, LIMIT

ACTIONS = tuple(Action(accelerate=motion == 0, brake_reverse=motion == 2, steering=steer)
                for motion in range(3) for steer in (-1., 0., 1.))

RANGE = 144
GRID = 3
ANGLES = tuple(i*30 for i in range(12))
RAY_ANGLES = np.deg2rad(ANGLES)
DISTANCES = np.arange(0, RANGE+1, GRID)
FEATURE_NAMES = ('velocity_forward', 'velocity_right', 'steering',
                 *(f'road_exit_{a:03d}deg' for a in ANGLES),
                 *(f'obstacle_{a:03d}deg' for a in ANGLES),
                 *(f'vehicle_{i}_{name}' for i in range(2) for name in
                   ('presence','forward','right','velocity_forward','velocity_right')))
SCALES = (120.,60.,1., *((RANGE,)*24), *((1.,144.,72.,120.,60.)*2))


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


def encode_observation(p, origin, roads, danger, vehicles=()):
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
    slots=vehicle_slots(p,vehicles)
    return (p['vx']*c+p['vy']*s,-p['vx']*s+p['vy']*c,p['steer'],
            *map(int,road_exit),*map(int,first(obstacle)),*slots)
