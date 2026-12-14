"""Learner-independent episode collection, metrics, and promotion checks."""

from dataclasses import asdict
from math import cos, hypot, sin, sqrt, tau
from collections import Counter, deque
from copy import copy

from .environment import (ACTIONS, FOCUS_SCHEMA, LENGTH, RANGE, TRAFFIC_SCHEMA, WIDTH,
                          active_vehicles, geometry, nearby_vehicles)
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
        # Exclude intersections and motion across a road. Require sustained forward motion on it.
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
        from .scenarios import boundary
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
    from game.city import on_city_road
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
