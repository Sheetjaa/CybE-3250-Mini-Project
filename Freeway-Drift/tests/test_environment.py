import math
import random
import unittest
from unittest.mock import patch

from game.simulation import World
from rl.environment import (ACTIONS, FOCUS_SCHEMA, ConflictResolution, Environment, ParkedCar, ParkedWorld,
                            PassDetector, Spawn, active_vehicles, nearest_parked, vehicle_slots)
from rl.evaluation import classify_avoidance, late_revisit_fraction, parked_contact_time, rollout
from rl.scenarios import (Approach, VALID_CITIES, focus_suite, make_approach, obstacle_practice, start,
                          straight_hits, survival_scenario)


TASK=dict(mode='parked',schema='survival-parked-v1',reward='active',horizon=600,action_repeat=6)


class EnvironmentTests(unittest.TestCase):
    def test_actions_keep_the_checkpoint_order(self):
        self.assertEqual([(a.accelerate,a.brake_reverse,a.steering) for a in ACTIONS],
                         [(motion==0,motion==2,side) for motion in range(3) for side in (-1.,0.,1.)])

    def test_vehicle_sensor_slots_and_zero_fill(self):
        car=dict(x=0.,y=0.,a=math.pi/2,vx=3.,vy=7.)
        _,empty=nearest_parked(car,())
        self.assertEqual(empty,(0.,)*10)
        detected,actual=nearest_parked(car,(ParkedCar(0,144,0),ParkedCar(3,20,0),
                                             ParkedCar(-2,15,0),ParkedCar(0,145,0)))
        self.assertEqual(detected,3)
        for a,b in zip(actual,(1.,15.,2.,-7.,3.,1.,20.,-3.,-7.,3.)):
            self.assertAlmostEqual(a,b)

    def test_live_vehicle_slots_are_sorted_and_rotate_velocity(self):
        ego=dict(x=0.,y=0.,a=math.pi/2,vx=3.,vy=7.)
        vehicles=[('far',0,145,0,20,0),('third',30,0,0,20,0),
                  ('b',0,12,0,10,20),('a',0,12,0,-8,0)]
        slots=vehicle_slots(ego,vehicles)
        for actual,expected in zip(slots,(1.,12.,0.,-7.,11.,1.,12.,0.,13.,-7.)):
            self.assertAlmostEqual(actual,expected)
        self.assertEqual(vehicle_slots(ego,()),(0.,)*10)

    def test_moving_collision_uses_original_game_contact_and_terminates(self):
        task=dict(TASK,mode='moving',schema='survival-traffic-v1',horizon=1)
        env=Environment(task)
        env.reset(Approach(Spawn(8224,0.,0.,0.),(),'moving',traffic=True,traffic_limit=1))
        traffic=env.world.traffic[0]
        traffic.update(axis=0,lane=-20,dir=1,pos=-23.,speed=60.)
        parts,terminated,truncated,event=env.step_frame(4)
        self.assertTrue(event['collision'] and terminated and not truncated)
        self.assertEqual(env.world.hit_types,{'moving_vehicle'})
        self.assertEqual(parts['collision'],-8.)

    def test_native_moving_slot_relative_velocity_and_blocking(self):
        world=World(8224,traffic=True)
        world.car.update(x=0.,y=0.,a=0.,vx=30.,vy=-4.)
        world.traffic=world.traffic[:1]
        entry=world.traffic[0]
        entry.update(axis=0,lane=20,dir=-1,pos=80.,speed=60.,blocked=False)
        self.assertEqual(vehicle_slots(world.car,active_vehicles(world))[:5],(1.,80.,0.,-90.,4.))
        entry['blocked']=True
        self.assertEqual(vehicle_slots(world.car,active_vehicles(world))[:5],(1.,80.,0.,-30.,4.))

    def test_focus_rewards_and_timeout_are_terminal(self):
        settings=dict(TASK,schema=FOCUS_SCHEMA,reward='conflict',horizon=12)
        from dataclasses import replace
        case=replace(focus_suite('validation',2)[0],speed=0.)
        episode=rollout(Environment(settings),case,lambda _: (4,{}))
        first,last=episode['decisions']
        self.assertEqual((first['reward'],last['reward']),(-.01,-1.))
        self.assertEqual(episode['summary']['outcome'],'task_timeout')
        self.assertEqual((last['terminated'],last['truncated']),(True,False))
        self.assertEqual(first['observation'][37],1.)
        self.assertEqual(last['observation'][37],.5)
        self.assertEqual(set(first['components']),{'step_cost','success','collision','task_timeout'})

    def test_focus_requires_sustained_pass_or_actual_cross_street(self):
        world=World(8224,traffic=False)
        world.car.update(x=-60.,y=0.)
        blocker=ParkedCar(40.,0.,0.)
        tracker=ConflictResolution(world,blocker)
        for _ in range(90):
            self.assertIsNone(tracker.step(dict(x=85.,y=28.,a=0.,vx=0.,vy=0.),True,False))
            self.assertIsNone(tracker.step(dict(x=-105.,y=0.,a=0.,vx=-40.,vy=0.),True,False))
        for i in range(71):
            self.assertIsNone(tracker.step(dict(x=74.+i/2,y=30.,a=0.,vx=30.,vy=0.),True,False))
        self.assertEqual(tracker.step(dict(x=110.,y=30.,a=0.,vx=30.,vy=0.),True,False),'pass')
        tracker=ConflictResolution(world,blocker)
        for i in range(71):
            self.assertIsNone(tracker.step(dict(x=0.,y=55+i/2,a=math.pi/2,vx=0.,vy=30.),True,False))
        self.assertEqual(tracker.step(dict(x=0.,y=91.,a=math.pi/2,vx=0.,vy=30.),True,False),'detour')

    def test_single_vehicle_practice_is_visible_and_preserves_episode_rules(self):
        settings=dict(TASK,schema='survival-traffic-v1',horizon=3600,parked_density=12)
        rng=random.Random(151)
        for _ in range(10):
            case=obstacle_practice(settings,rng,VALID_CITIES,1)
            env=Environment(settings)
            obs=env.reset(case)
            self.assertEqual((len(case.parked),len(obs),obs[27],obs[32]),(1,37,1.,0.))
            self.assertGreaterEqual(case.distance,112.)
            self.assertLessEqual(case.distance,141.)
            self.assertTrue(env.world.car['vx']**2+env.world.car['vy']**2>=99.)
            self.assertFalse(env.finish_on_pass)

    def test_contact_time_and_collision_reward_are_independent(self):
        car=ParkedCar(100.,0.,0.)
        self.assertAlmostEqual(parked_contact_time((0.,0.,0.,40.,0.),car),1.8)
        self.assertIsNone(parked_contact_time((0.,30.,0.,40.,0.),car))
        env=Environment(dict(TASK,horizon=1,collision_penalty=-2.))
        case=Approach(Spawn(8224,0.,0.,0.),(ParkedCar(29.,0.,0.),),'parked',speed=120.)
        env.reset(case)
        parts,terminated,truncated,_=env.step_frame(1)
        self.assertEqual(parts['collision'],-2.)
        self.assertTrue(terminated and not truncated)

    def test_full_mode_keeps_original_traffic_and_records_native_poses(self):
        task=dict(TASK,mode='full',schema='survival-traffic-v1',horizon=6,default_start_fraction=1.)
        case=survival_scenario(task,random.Random(2),(8224,))
        e=rollout(Environment(task),case,lambda obs:(4,{}))
        self.assertEqual((case.spawn.x,case.spawn.y,case.spawn.angle),(0.,30.,-math.pi/2))
        self.assertEqual(len(e['decisions'][0]['observation']),37)
        self.assertEqual(len(e['traffic'][0][1]),25)
        self.assertEqual(e['traffic'][-1][0],e['summary']['frames'])
        self.assertNotEqual(e['traffic'][0][1],e['traffic'][-1][1])

    def test_revisit_metric_distinguishes_new_streets_from_loop(self):
        self.assertEqual(late_revisit_fraction([(i,0) for i in range(3601)]),0.)
        self.assertGreater(late_revisit_fraction([(i%480,0) for i in range(3601)]),.90)

    def test_detour_requires_a_distinct_street_and_sustained_motion(self):
        city=dict(x_streets=[0,310],y_streets=[0,310])
        horizontal=[(200,0,0,12,0,0,False,True)]*10
        vertical=[(310,120,0,0,12,0,False,True)]*61
        events=[dict(start=0,end=10,result='avoided')]
        self.assertEqual(classify_avoidance(events,horizontal+vertical,city),1)
        self.assertEqual(events[0]['maneuver'],'detour')
        self.assertEqual(classify_avoidance(events,horizontal+vertical[:-1],city),0)

    def test_mirrored_starts_and_stationary_collision(self):
        rng=random.Random(14491)
        for side in (-1,1):
            for group in ('boundary','interior'):
                case=make_approach(rng,VALID_CITIES,'partial',side,group)
                world=ParkedWorld(case.spawn.seed,case.parked)
                self.assertTrue(straight_hits(world,case))
                self.assertIn('vehicle',world.hit_types)
                self.assertEqual(math.copysign(1.,case.offset),side)
                env=Environment(TASK)
                obs=env.reset(case)
                self.assertEqual(len(obs),37)
                self.assertAlmostEqual(obs[0],case.speed)
                self.assertAlmostEqual(obs[30],-case.speed)
                for _ in range(156):
                    parts,terminated,truncated,info=env.step_frame(1)
                    if terminated:
                        break
                self.assertTrue(terminated and info['collision'] and not truncated)
                self.assertEqual(parts['collision'],-8.)

    def test_parking_truncates_and_keep_recording_alignment(self):
        task=dict(TASK,mode='clear',schema='survival-rays-v1',horizon=12)
        spawn=start(random.Random(100),(8224,))
        episode=rollout(Environment(task),Approach(spawn,(),'clear'),lambda obs:(4,{}))
        self.assertEqual(len(episode['frames']),13)
        self.assertEqual(episode['summary']['outcome'],'timeout')
        self.assertTrue(episode['decisions'][-1]['truncated'])
        self.assertFalse(episode['decisions'][-1]['terminated'])
        self.assertEqual(episode['summary']['components']['movement'],0.)
        self.assertAlmostEqual(episode['summary']['return'],.0002*12)

    def test_renewable_window_and_active_revisit_credit(self):
        case=Approach(start(random.Random(100),(8224,)),(),'clear')
        env=Environment(dict(TASK,horizon=3600))
        env.reset(case)
        world=env.world
        road=next(r for r in world.city['roads'] if r['width']==88 and r['length']>200)
        x,y=road['x']+65,road['y']+44
        self.assertAlmostEqual(env.activity.step(1,x,y,0,32,0,True,False),.0018)
        self.assertEqual(env.activity.step(2,x+22,y,0,-15,0,True,False),0.)
        self.assertEqual(env.activity.step(3,x,y,0,32,0,True,False),0.)
        env.activity.step(4,x+22,y,0,32,0,True,False)
        self.assertAlmostEqual(env.activity.step(723,x,y,0,32,0,True,False),.0018)
        def advance(frame,i):
            def step(_):
                world.frame=frame
                world.car.update(x=x+30*i,y=y,vx=60.)
            with patch.object(world,'step',side_effect=step):
                return env.step_frame(1)[0]['novelty']
        self.assertEqual([advance(n,i) for n,i in ((1,0),(2,1),(3,2),(61,0),(62,3),(1261,0))],
                         [.025,.025,0.,0.,.025,.025])

    def test_online_confirmation_is_one_shot_and_rejects_invalid_crossings(self):
        for invalid in (None,'reverse','offroad','hit','shortcut'):
            with self.subTest(invalid=invalid):
                tracker=PassDetector(ParkedCar(0.,0.,0.))
                paid=[]
                for i in range(1,361):
                    x=-80+i*.65
                    grass=(invalid=='offroad' and i==210) or (invalid=='shortcut' and i==135)
                    reverse=invalid=='reverse' and i==210
                    if tracker.step(i,x,25.,0.,-10. if reverse else 39.,0.,not grass,invalid=='hit' and i==210):
                        paid.append(i)
                self.assertEqual(paid,[] if invalid else [tracker.crossing+120])
        for initial in (30.,-10.):
            tracker=PassDetector(ParkedCar(0.,0.,0.))
            for i in range(220):
                self.assertFalse(tracker.step(i,initial+i,25.,0.,39.,0.,True,False))


if __name__ == '__main__':
    unittest.main()
