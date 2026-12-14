"""Evaluate a saved policy on fixed scenarios and optionally record its gameplay."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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

from rl import resolve_path
from rl.environment import Environment, FOCUS_SCHEMA, observation_schema
from rl.evaluation import audit_moving_collision
from rl.behavior import RECOVERY_CAUSES, analyze_motion, certified_cases, recovery_episode
from rl.scenarios import (Approach, LEGACY_TEST_CITIES, NEW_TEST_CITIES, TRAIN_CITIES, VALID_CITIES,
                          from_dict, suites, survival_scenario, validation_suite)
from rl.trainer import (CONFIG, PPO_CONFIG, PPO_FORMAT, agent_from_checkpoint, load_run_config,
                        model_path, ppo_evaluation, read_checkpoint, run_evaluation, write_episode, write_json)


def main():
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


if __name__=='__main__':
    main()
