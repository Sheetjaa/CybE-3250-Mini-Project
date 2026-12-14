"""Configuration, shared training loop, run logs and checkpoint I/O."""

import argparse
import gzip
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from . import ROOT, archive_root, resolve_path
from .dqn import DQN, Transition
from .environment import ACTIONS, FOCUS_SCHEMA, TRAFFIC_SCHEMA, Environment, observation_schema
from .evaluation import assess, assess_focus, assess_survival, rollout, summarize
from .scenarios import (TRAIN_CITIES, VALID_CITIES, LEGACY_TEST_CITIES, NEW_TEST_CITIES,
                        focus_scenario, focus_suite, obstacle_practice, obstacle_suite, sample, survival_scenario,
                        survival_suite, validation_suite)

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
    data=json.loads(resolve_path(path).read_text())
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
        from .ppo import PPO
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
    # An event that qualifies as a physical pass is classified once, even if it also switched roads.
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
    from .ppo import PPO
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
        from .visualization.plots import plot
        plot(out,out/'learning.png')
        live('ready for gameplay comparison' if gameplay_tuning else
             'validation passed' if state['promoted'] else 'stopped at validation gate')
        return state['promoted']

    # Log both inference modes on a separate suite after checkpoint selection.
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
    from .visualization.plots import plot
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
    from .behavior import RECOVERY_CAUSES, recovery_episode, recovery_metrics
    from .evaluate import evaluate_recovery_group
    from .visualization.plots import plot_recovery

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


def main(argv=None):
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
                from .evaluation import late_revisit_fraction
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
