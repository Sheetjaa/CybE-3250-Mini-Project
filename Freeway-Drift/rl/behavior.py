"""Frame-based motion and obstruction diagnostics for frozen gameplay policies."""

from collections import Counter
from itertools import groupby
from math import atan2, cos, hypot, pi, sin

from game.city import on_city_road
from game.simulation import CELL, LIMIT, World
from .environment import ACTIONS, active_vehicles, encode_observation, geometry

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


def analyze_motion(episode, *, seconds=1., initial_obstruction=None):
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
        elif i-low_since>=window:
            begin=i-window
            dx,dy=frames[i][0]-frames[begin][0],frames[i][1]-frames[begin][1]
            attempts=sum(actions[k] is not None and ACTIONS[actions[k]].accelerate for k in range(begin+1,i+1))
            if hypot(dx,dy)<MOTION_SPEED and attempts>=window/2:
                cause=nearby(i)
                if cause or any(k in hit_set for k in range(begin+1,i+1)):
                    pending=event(begin,i,cause or 'other causes')
                    pending['trigger_evidence']=dict(seconds=window/FPS,peak_speed=max(speed[begin+1:i+1]),
                                                     displacement=hypot(dx,dy),acceleration_fraction=attempts/window,
                                                     contact_frames=sum(k in hit_set for k in range(begin+1,i+1)))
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


def contact_start(seed, cause, rng):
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
        return dict(seed=seed,cause=cause,car=world.car.copy(),traffic=[t.copy() for t in world.traffic],
                    rng_state=world.rng_state,approach=dict(x=x,y=y,heading=heading,speed=speed,
                      frames=world.frame,action=prelude,contacted_vehicles=known,contact_count=world.collisions,
                      target_blocked_at_contact=target['blocked'] if target else None))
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


def recovery_case(seed, cause, rng):
    case=contact_start(seed,cause,rng)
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
    # Both alternatives are tested on every accepted state. The probes never act in a policy episode.
    case['witnesses']=dict(forward_only=forward,with_reverse=reverse)
    return case


def recovery_episode(case, policy, repeat=6, horizon=12*FPS):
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
    while world.frame<horizon:
        obs=encode_observation(world.car,origin,roads,danger,vehicles=active_vehicles(world))
        action,diagnostics=policy(obs)
        start=world.frame
        before=world.collisions
        for _ in range(min(repeat,horizon-start)):
            last=world.collisions
            world.step(ACTIONS[action])
            capture(world.collisions>last)
            current,previous=episode['frames'][-1],episode['frames'][-2]
            distance+=hypot(current[0]-previous[0],current[1]-previous[1])
            stopped=stopped+1 if hypot(current[3],current[4])<MOTION_SPEED else 0
        episode['decisions'].append(dict(frame=start,end=world.frame,observation=obs,action=action,**diagnostics,
                                          event='contact' if world.collisions>before else None,survival=world.time,
                                          distance=distance,stationary=stopped/FPS,
                                          reward=0.,cumulative=0.,components={},terminated=False,
                                          truncated=world.frame==horizon))
        traffic_frame()
    episode['summary']=dict(outcome='recovery diagnostic',seconds=horizon/FPS,collision=bool(world.collisions),
                            collision_kind='post_contact' if world.collisions else None,
                            approach=case['approach'],additional_contacts=world.collisions,
                            behavior=case['cause'])
    analysis=analyze_motion(episode,initial_obstruction=case['cause'])
    episode['motion_analysis']=analysis
    primary=analysis['stuck'][0]
    episode['summary'].update(recovered=primary['forward_resumed'],recovery_seconds=primary['duration'],
                              escape_used_reverse=primary['reversing_used'],became_stuck_again=primary['became_stuck_again'],
                              additional_contact_frames=primary['additional_contact_frames'],
                              motion_analysis=analysis['totals'],witnesses=case['witnesses'])
    return episode
