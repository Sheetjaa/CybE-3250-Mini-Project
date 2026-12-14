import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from rl.dqn import DQN, Transition
from rl.environment import Environment
from rl.evaluation import rollout
from rl.scenarios import LEGACY_TEST_CITIES, NEW_TEST_CITIES, TRAIN_CITIES, VALID_CITIES, suite
from rl.trainer import (CONFIG, PPO_CONFIG, agent_from_checkpoint, checkpoint, load_run_config,
                        GAMEPLAY_GATES, obstacle_improving, ppo_gameplay_score, ppo_promotion,
                        ppo_score, model_path, read_checkpoint, recovery_refinement_rank)
from rl.ppo import PPO, advantages


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_wall_recovery_refinement_rejects_a_regression_in_either_mode(self):
        from rl.behavior import RECOVERY_CAUSES

        def outcome(wall, boundary):
            by_cause={cause:dict(success_rate=1.) for cause in RECOVERY_CAUSES}
            by_cause['building obstruction']['success_rate']=wall
            by_cause['map boundary']['success_rate']=boundary
            return dict(summary=dict(by_cause=by_cause,episodes=140,clean=45,forward_continuation=115,
                                     contact_frames=280,additional_contacts=330,mean_escape_seconds=3.,
                                     success_rate=sum(row['success_rate'] for row in by_cause.values())/6))

        baseline={mode:outcome(.55,1.) for mode in ('deterministic','stochastic')}
        candidate=dict(deterministic=outcome(.75,.95),stochastic=outcome(.75,1.))
        self.assertTrue(recovery_refinement_rank(candidate,baseline,.05,.10)['eligible'])
        candidate['stochastic']=outcome(.75,.90)
        result=recovery_refinement_rank(candidate,baseline,.05,.10)
        self.assertFalse(result['eligible'])
        self.assertFalse(result['retention'])

    def test_focus_warm_transfer_preserves_base_policy_and_can_reintegrate(self):
        seed=load_run_config(PPO_CONFIG,1)
        focus=load_run_config(PPO_CONFIG,2,'conflict-focus')
        ordinary=load_run_config(PPO_CONFIG,2)
        a=PPO(seed['seed'],Environment(seed['task']).schema['scales'],seed['agent'])
        with TemporaryDirectory() as tmp:
            old=Path(tmp)/'old.pt'
            checkpoint(old,seed,a,{})
            expanded=agent_from_checkpoint(read_checkpoint(old),focus)
            new=Path(tmp)/'focus.pt'
            checkpoint(new,focus,expanded,{})
            restored=agent_from_checkpoint(read_checkpoint(new),ordinary)
        obs=(.125,)*37
        self.assertEqual(a.choose(obs),expanded.choose(obs+(0.,)*5))
        self.assertEqual(a.choose(obs),restored.choose(obs))
        self.assertEqual(torch.count_nonzero(expanded.actor[0].weight[:,37:]).item(),0)
        self.assertEqual(torch.count_nonzero(expanded.critic[0].weight[:,37:]).item(),0)

    def test_bootstrap_masks_success_but_keeps_time_limit(self):
        cfg=load_run_config(CONFIG,1)['agent']
        for terminal in (True,False):
            learner=DQN(1,[1.]*37,dict(cfg,warmup=1,batch=1,train_every=1))
            obs=(.1,)*37
            learner.learn(Transition(obs,1,.8,obs,terminal,not terminal),trace=True)
            row=learner.trace
            self.assertAlmostEqual(row['bellman_target'],.8+(0. if terminal else .99*max(row['target_next_q'])),places=6)
            self.assertNotEqual(row['weight_before'],row['weight_after'])

    def test_recovery_preserves_fifo_rng_and_next_update(self):
        cfg=load_run_config(CONFIG,1)
        cfg['agent'].update(warmup=4,batch=4,train_every=1)
        a=agent_from_checkpoint(read_checkpoint('renewable'),cfg)
        steps=[Transition((float(i),)*37,2,.3,(float(i+1),)*37,False,False) for i in range(7)]
        for step in steps[:-1]:
            a.learn(step)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'run.pt'
            checkpoint(p,cfg,a,{},random.Random(9))
            b=agent_from_checkpoint(read_checkpoint(p),cfg,resume=True)
        self.assertEqual(list(a.memory),list(b.memory))
        self.assertEqual(a.rng.getstate(),b.rng.getstate())
        a.learn(steps[-1]); b.learn(steps[-1])
        self.assertEqual(a.last_loss,b.last_loss)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.online.parameters(),b.online.parameters())))

    def test_gae_bootstraps_timeout_without_crossing_reset(self):
        result=advantages(torch.tensor([1.,2.,9.]),torch.tensor([0.,1.,0.]),
                          torch.tensor([0.,4.,99.]),torch.tensor([False,False,True]),
                          torch.tensor([False,True,False]),.5,.8)
        torch.testing.assert_close(result,torch.tensor([2.2,3.,9.]))

    def test_ppo_resume_matches_sampling_and_optimizer(self):
        cfg=load_run_config(PPO_CONFIG,1)
        cfg['agent'].update(minibatch=2,epochs=2)
        a=PPO(cfg['seed'],Environment(cfg['task']).schema['scales'],cfg['agent'])
        obs=(.1,)*37

        def collect(agent, step):
            action,diag=agent.choose(obs,stochastic=True)
            agent.collect(dict(observation=obs,action=action,reward=float(step),terminated=False,
                               truncated=step==3,**diag),obs)
            return action,diag

        for i in range(3):
            collect(a,i)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'recovery.pt'
            checkpoint(path,cfg,a,{},random.Random(1))
            b=agent_from_checkpoint(read_checkpoint(path),cfg,resume=True)
            transfer=agent_from_checkpoint(read_checkpoint(path),load_run_config(PPO_CONFIG,2))
        self.assertEqual(a.choose(obs),transfer.choose(obs))
        self.assertEqual((transfer.decisions,transfer.updates,len(transfer.buffer)),(0,0,0))
        self.assertEqual(collect(a,3),collect(b,3))
        self.assertEqual(len(a.choose(obs)[1]['probabilities']),9)
        a.optimize(trace=True)
        b.optimize(trace=True)
        self.assertEqual(a.metrics,b.metrics)
        self.assertEqual(a.trace,b.trace)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.parameters,b.parameters)))
        self.assertEqual(len(a.buffer),0)
        self.assertNotEqual(a.trace['actor_critic_weights_before'],a.trace['actor_critic_weights_after'])

    def test_promotion_requires_current_and_retained_skills(self):
        self.assertEqual(ppo_promotion({'gates':{'survival':True}},[{'gates':{'movement':False}}]),
                         {'survival':True,'retain_stage_1':False})

    def test_gameplay_ranking_uses_safety_gates_and_ignores_retention(self):
        good=dict(survival_rate=.94,vehicle_collision_rate=.06,avoidance_rate=.85,median_moving=.99,
                  median_latter_moving=.97,parking_rate=.02,local_rate=.04,median_coverage=120)
        gates=dict.fromkeys(GAMEPLAY_GATES,True)
        dense={'summary':good,'gates':dict(gates,retain_stage_3=False)}
        baseline={'summary':dict(good,survival_rate=.82),'gates':dict(gates,survival=False,retain_stage_3=True)}
        parking={'summary':dict(good,survival_rate=1.,parking_rate=.25),'gates':dict(gates,parking=False)}
        self.assertGreater(ppo_gameplay_score(dense),ppo_gameplay_score(baseline))
        self.assertGreater(ppo_gameplay_score(dense),ppo_gameplay_score(parking))
        self.assertGreater(ppo_gameplay_score(baseline),ppo_gameplay_score(parking))

    def test_mixed_gameplay_keeps_the_original_validation_and_retention_gates(self):
        cfg=load_run_config(PPO_CONFIG,4,'mixed-gameplay')
        ordinary=load_run_config(PPO_CONFIG,4)
        self.assertEqual(cfg['promotion'],ordinary['promotion'])
        self.assertEqual(cfg['agent'],ordinary['agent'])
        self.assertEqual(cfg['retention_stages'],[1,3])
        self.assertEqual(cfg['prior_tasks'],[ordinary['prior_tasks'][0],ordinary['prior_tasks'][2]])
        self.assertEqual(cfg['validate_every'],10_000)
        self.assertEqual(cfg['training_tasks']['moving']['traffic_limit'],10)
        self.assertEqual({t['reward'] for t in cfg['training_tasks'].values()},{'active'})
        summary=dict(survival_rate=1.,median_distance=800,median_latter_moving=1.,local_rate=0.,
                     parking_rate=0.,vehicle_collision_rate=0.,avoidance_rate=1.,median_coverage=50)
        gates=dict(survival=True,local=True,parking=True,retain_stage_1=True,retain_stage_3=True)
        perfect_but_regressed=ppo_score({'summary':summary},dict(gates,retain_stage_3=False),mixed=True)
        retained=ppo_score({'summary':dict(summary,survival_rate=.85)},dict(gates,survival=False),mixed=True)
        self.assertGreater(retained,perfect_but_regressed)

    def test_independent_gameplay_uses_disjoint_cities_and_full_horizons(self):
        from rl.evaluate import independent_manifest, wilson_interval
        cfg=load_run_config(PPO_CONFIG,4)
        manifest=independent_manifest({'schema':Environment(cfg['task']).schema,'config':cfg},'digest',13247)
        cities=manifest['test_cities']
        self.assertEqual(len(cities),len(set(cities)))
        self.assertTrue(set(cities).isdisjoint(TRAIN_CITIES+VALID_CITIES+LEGACY_TEST_CITIES+NEW_TEST_CITIES))
        for horizon,count in ((60,50),(120,50),(300,10)):
            group=manifest['groups'][f'full-{horizon}s']
            self.assertEqual(len(group['cases']),count)
            self.assertEqual(group['task']['horizon'],horizon*60)
            self.assertTrue(all(case['traffic'] and case['traffic_limit'] is None for case in group['cases']))
        lower,upper=wilson_interval(45,50)
        self.assertLess(lower,.90)
        self.assertGreater(upper,.90)

    def test_zero_vehicle_transfer_changes_only_unused_columns(self):
        cfg=load_run_config(PPO_CONFIG,1)
        a=PPO(cfg['seed'],Environment(cfg['task']).schema['scales'],cfg['agent'])
        clear=(.12,)*27+(0.,)*10
        active=clear[:27]+(1.,60.,-12.,-25.,0.)+(0.,)*5
        before=[p.detach().clone() for p in a.parameters]
        reference=a.choose(clear)
        seen=a.choose(active)
        a.clear_vehicle_inputs()
        self.assertEqual(reference,a.choose(clear))
        self.assertNotEqual(seen,a.choose(active))
        self.assertEqual(reference,a.choose(active))
        for parameter,old in zip(a.parameters,before):
            if parameter.shape==(64,37):
                self.assertEqual(torch.count_nonzero(parameter[:,27:]).item(),0)
                torch.testing.assert_close(parameter[:,:27],old[:,:27],rtol=0,atol=0)
            else:
                torch.testing.assert_close(parameter,old,rtol=0,atol=0)

    def test_obstacle_extension_requires_genuine_exposed_improvement(self):
        summary=dict(with_encounter=.70,avoidance_rate=.4,pass_or_detour_rate=.2,genuine_passes=2,local_rate=.1)
        first={'diagnostic':{'summary':summary}}
        better=dict(summary,pass_or_detour_rate=.4,genuine_passes=4)
        self.assertTrue(obstacle_improving([first,first,{'diagnostic':{'summary':better}}]))
        for changes in (dict(with_encounter=.3),dict(local_rate=.5),dict(genuine_passes=1)):
            self.assertFalse(obstacle_improving([first,first,{'diagnostic':{'summary':dict(better,**changes)}}]))

    def test_legacy_resume(self):
        if not model_path('renewable-resume').is_file():
            self.skipTest('Requires the external renewable-resume training archive')
        cfg=load_run_config(CONFIG,1)
        recovery=agent_from_checkpoint(read_checkpoint('renewable-resume'),cfg,resume=True)
        self.assertEqual((recovery.decisions,recovery.updates,len(recovery.memory)),(20000,4873,20000))

    def test_focused_prefix(self):
        long=load_run_config(CONFIG,2)
        short=load_run_config(CONFIG,2,'focused')
        bonus=load_run_config(CONFIG,2,'focused-bonus')
        agent=agent_from_checkpoint(read_checkpoint('renewable'),long,warm=True)
        for case in suite(91283,VALID_CITIES,'partial')[8:]:
            recorded=rollout(Environment(short['task']),case,agent.choose)
            if recorded['summary']['outcome']=='success':
                break
        else:
            self.fail('known archive policy failed every partial obstacle test')
        comparison=rollout(Environment(bonus['task']),case,agent.choose)
        full=rollout(Environment(long['task']),case,agent.choose)
        self.assertEqual(recorded['frames'],comparison['frames'])
        self.assertEqual(full['frames'][:len(recorded['frames'])],recorded['frames'])
        self.assertEqual(comparison['summary']['components']['pass_bonus'],1.)
        self.assertEqual(recorded['summary']['components']['pass_bonus'],0.)
        self.assertTrue(comparison['decisions'][-1]['terminated'])
        self.assertFalse(full['decisions'][len(recorded['decisions'])-1]['terminated'])


if __name__ == '__main__':
    unittest.main()
