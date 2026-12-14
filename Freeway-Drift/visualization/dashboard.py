"""Serve the local survival dashboard and recorded driving episodes."""

import argparse
from bisect import bisect_right
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, urlsplit

ROOT=Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

from rl.environment import geometry


def roots(custom=None):
    if custom:
        return [Path(custom)]
    index=ROOT/'experiments/archive.json'
    location=os.getenv('FREEWAY_ARCHIVE')
    archive=Path(location).expanduser() if location else ROOT/json.loads(index.read_text())['snapshot']
    return [ROOT/'experiments',archive/'curriculum_runs',ROOT/'experiments/gallery']


def handler(run_roots):
    if isinstance(run_roots,Path):
        run_roots=[run_roots]

    class Dashboard(BaseHTTPRequestHandler):
        def do_GET(self):
            request=urlsplit(self.path)
            args=parse_qs(request.query)
            try:
                if request.path=='/':
                    self.send_file(Path(__file__).with_name('viewer.html'),'text/html; charset=utf-8')
                    return
                runs={}
                for root in run_roots:
                    if root.is_dir():
                        for path in root.iterdir():
                            if (path/'configuration.json').is_file() and (path/'episodes').is_dir():
                                runs.setdefault(path.name,path)
                if request.path=='/runs':
                    self.send_json(sorted(runs))
                    return
                name=args.get('run',[''])[0]
                if name not in runs:
                    raise FileNotFoundError(name)
                path=runs[name]
                if request.path=='/index':
                    data={}
                    for key in ('configuration','live','progress','held_out','retention','slot_counterfactual'):
                        file=path/f'{key}.json'
                        data[key]=json.loads(file.read_text()) if file.exists() else None
                    if data['configuration'].get('observation',{}).get('version')=='survival-traffic-v1' and data['progress']:
                        data['progress'].pop('optimization',None)
                    audit=path/'collision-audit.json'
                    data['audited_collisions']=[row['summary'] for row in json.loads(audit.read_text()).values()] if audit.exists() else []
                    data['recordings']=sorted(p.name.removesuffix('.json.gz') for p in (path/'episodes').glob('*.json.gz'))
                    self.send_json(data)
                elif request.path=='/episode':
                    ep=args.get('id',[''])[0]
                    if not re.fullmatch(r'[a-z0-9-]+',ep):
                        raise FileNotFoundError(ep)
                    with gzip.open(path/'episodes'/f'{ep}.json.gz','rb') as stream:
                        self.send_bytes(stream.read(),'application/json')
                elif request.path=='/map':
                    seed=int(args.get('seed',['0'])[0])
                    cfg=json.loads((path/'configuration.json').read_text())
                    cities=(cfg['train_cities']+cfg['validation_cities']+cfg['test_cities']
                            +cfg.get('confirmation_cities',[])+cfg.get('retention_cities',[]))
                    if seed not in cities:
                        raise FileNotFoundError(seed)
                    world,*_=geometry(seed)
                    self.send_json(dict(roads=world.city['roads'],buildings=world.buildings))
                else:
                    raise FileNotFoundError(request.path)
            except (FileNotFoundError,EOFError,ValueError):
                self.send_error(404,'Run or episode unavailable')

        def send_file(self,path,mime):
            self.send_bytes(path.read_bytes(),mime)

        def send_json(self,data):
            self.send_bytes(json.dumps(data).encode(),'application/json')

        def send_bytes(self,data,mime):
            self.send_response(200)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(data)

    return Dashboard


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path)
    parser.add_argument('--play',type=Path,help='open a saved episode in the native game renderer')
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    if args.play:
        play(args.play,args.speed)
        return
    with ThreadingHTTPServer(('127.0.0.1',args.port),handler(roots(args.runs))) as server:
        print(f'Survival dashboard: http://127.0.0.1:{args.port}',flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def play(episode_path, speed=1.):
    from math import cos, hypot, radians, sin
    import pygame
    from game.renderer import Renderer
    from game.simulation import World
    from rl.environment import ANGLES, ParkedCar, ParkedWorld

    if not .1<=speed<=8.:
        raise ValueError('speed must be between .1 and 8')
    with gzip.open(episode_path,'rt') as stream:
        data=json.load(stream)
    frames=data['frames']
    decisions=data['decisions']
    decision_starts=[r['frame'] for r in decisions]
    seed=data['spawn']['seed']
    world=(ParkedWorld(seed,tuple(ParkedCar(**car) for car in data['parked']),traffic=bool(data.get('traffic')))
           if 'parked' in data else World(seed,traffic=False))
    traffic_snapshots=data.get('traffic',[])
    traffic_starts=[row[0] for row in traffic_snapshots]
    pygame.display.init()
    pygame.font.init()
    try:
        screen=pygame.display.set_mode((1100,760))
        pygame.display.set_caption(f'Freeway Drift Survival · {episode_path.name}')
        renderer=Renderer(screen.get_size())
        font=pygame.font.Font(None,25)
        clock=pygame.time.Clock()
        frame=0.
        paused=False
        active=True
        while active:
            dt=clock.tick(60)
            for event in pygame.event.get():
                if event.type==pygame.QUIT:
                    active=False
                elif event.type==pygame.KEYDOWN:
                    match=event.key
                    if match==pygame.K_ESCAPE:
                        active=False
                    elif match==pygame.K_SPACE:
                        paused=not paused
                    elif match==pygame.K_r:
                        frame=0.
                    elif match==pygame.K_PERIOD:
                        start=bisect_right(decision_starts,int(frame))
                        frame=decision_starts[start] if start<len(decision_starts) else len(frames)-1
                        paused=True
                    elif match in (pygame.K_LEFT,pygame.K_RIGHT):
                        frame=max(0,min(len(frames)-1,int(frame)+(-1 if match==pygame.K_LEFT else 1 if match==pygame.K_RIGHT else 6)))
                        paused=True
            if not paused:
                frame=min(len(frames)-1,frame+dt*.06*speed)
            i=int(frame)
            x,y,a,vx,vy,steer,hit,onroad=frames[i]
            world.car.update(x=x,y=y,a=a,vx=vx,vy=vy,steer=steer)
            world.camera.update(x=x,y=y)
            world.frame=i
            world.time=i/60.
            if traffic_starts:
                poses={key:(x,y) for key,x,y,_ in traffic_snapshots[bisect_right(traffic_starts,i)-1][1]}
                world.traffic=[car for car in world.traffic if car['id'] in poses]
                for car in world.traffic:
                    car['pos']=poses[car['id']][car['axis']]
            surface=renderer.draw(world.observe(),world.model)
            project=renderer.project
            j=bisect_right(decision_starts,i)-1
            row=decisions[j]
            px,py,angle,*_=frames[row['frame']]
            for idx,degree in enumerate(ANGLES):
                theta=angle+radians(degree)
                for dist,color in ((abs(row['observation'][3+idx]),'#90f0df'),(row['observation'][15+idx],'#ff666b')):
                    pygame.draw.line(surface,color,project(px,py,5),
                                     project(px+dist*cos(theta),py+dist*sin(theta),5))
            for slot,color in enumerate(('#fff0a5','#ffbeeb')):
                present,forward,right=row['observation'][27+slot*5:30+slot*5]
                if present:
                    c,s=cos(angle),sin(angle)
                    target=project(px+forward*c-right*s,py+forward*s+right*c,7)
                    pygame.draw.line(surface,color,project(px,py,5),target,2)
                    pygame.draw.circle(surface,color,target,4)
            trail=[project(f[0],f[1],1) for f in frames[:i+1:4]]
            if len(trail)>1:
                pygame.draw.lines(surface,'#ffd680',False,trail,2)
            screen.blit(surface,(0,0))
            pygame.draw.rect(screen,'#122924',(0,0,1100,102))
            status='COLLISION' if hit else ('ON ROAD' if onroad else 'OFF ROAD')
            policy_values=('P '+ ' '.join(f'{v:.2f}' for v in row['probabilities'])+
                           f' · V {row["critic_value"]:+.2f}' if 'probabilities' in row else
                           'Q '+' '.join(f'{v:+.2f}' for v in row.get('q_values',())))
            for y,line in enumerate((
                f'{episode_path.name} · frame {i}/{len(frames)-1} · {i/60:.2f}s · speed {hypot(vx,vy):.1f} · {status}',
                f'Action {row["action"]} · return {row["cumulative"]:+.3f} · '+policy_values,
                'Rewards ' + '   '.join(f'{key} {value:+.3f}' for key,value in row['components'].items()),
                'Space pause   R restart   arrows one frame   . one decision   Esc close',
            )):
                screen.blit(font.render(line,True,'#e3f5eb'),(10,7+y*24))
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__=='__main__':
    main()
