import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from agents.controller import Controller
from experiments import parallel_worker
from experiments.checkpoint import load_checkpoint, save_checkpoint
from experiments.core import file_hash
from experiments.protocol import scientific_protocol
from experiments.selection import Selection
from test_learning import FakeEnv


class ContinuousDQNTests(unittest.TestCase):
    def test_ddqn_continuation_keeps_full_learner_and_has_its_own_epsilon_clock(self):
        from experiments.runner import initialize_continuation
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            env = FakeEnv('dql')
            cfg = env.config['MODEL_CONFIG']
            cfg['double_q'] = 'true'
            cfg['q_architecture'] = 'fc_fc'
            policy = 'ddqn_full_parent_others_weights_v1'
            parent = Controller(env, 'dql', 11)
            branch = Controller(env, 'dql', 11)
            restored = Controller(env, 'dql', 11)
            try:
                # The episode-zero validation best is a valid, empty full checkpoint.
                self.assertEqual(parent.epsilon, 1.)
                save_checkpoint(path/'zero', {'controller':parent}, {'episode':0})
                self.assertEqual(initialize_continuation(branch, path/'zero', policy=policy), {'episode':0})
                self.assertEqual((branch.epsilon_steps, branch.exploration_mode), (0,'continuation'))
                self.assertAlmostEqual(branch.epsilon, .1)
                self.assertEqual(branch.replay.size, 0)

                obs = [np.ones(4, np.float32)] * 2
                for step in range(6):
                    decision = parent.act(obs, env, True)
                    parent.observe(obs, decision, [-1,-2], obs, step == 5, True)
                save_checkpoint(path/'parent', {'controller':parent}, {'episode':1})
                initialize_continuation(branch, path/'parent', policy=policy)
                self.assertEqual((branch.exploration_start, branch.learning_steps), (6,6))
                self.assertEqual((branch.replay.size, branch.minibatch_updates), (6,parent.minibatch_updates))
                self.assertEqual(branch.rng['replay'].rand(), parent.rng['replay'].rand())
                for a,b in zip(parent.sess.run(parent.variables), branch.sess.run(branch.variables)):
                    np.testing.assert_array_equal(a,b)
                for a,b in zip(parent.replay.arrays, branch.replay.arrays):
                    for field in a:
                        np.testing.assert_array_equal(a[field][:6], b[field][:6])
                # Only training steps advance the stage clock. Resume keeps its origin and mode.
                branch.act(obs, env, False)
                self.assertEqual(branch.epsilon_steps, 0)
                branch.learning_steps += 66000
                branch.scheduler_steps += 66000
                self.assertAlmostEqual(branch.epsilon, .055)
                save_checkpoint(path/'resume', {'controller':branch}, {'episode':50})
                load_checkpoint(path/'resume', {'controller':restored})
                self.assertEqual((restored.exploration_mode, restored.exploration_start,
                                  restored.learning_steps, restored.epsilon_steps), ('continuation',6,66006,66000))
                self.assertAlmostEqual(restored.epsilon, .055)
                restored.scheduler_steps += 66000
                self.assertAlmostEqual(restored.epsilon, .01)
                restored.scheduler_steps += 1000
                self.assertAlmostEqual(restored.epsilon, .01)
            finally:
                parent.close()
                branch.close()
                restored.close()

    def test_only_formal_seed11_dqn_owns_a_continuous_budget(self):
        task = dict(id='C01', map='grid', kind='formal', seed=11, algorithm='ddqn', flow=3000.)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            request = dict(task=task, target_episodes=None, finish_file=str(path/'finish'))
            with patch.object(parallel_worker, 'configure_model'), \
                    patch('experiments.validation.load_manifest', return_value=({'scenarios': []}, 'orig')), \
                    patch('experiments.runner._run') as worker:
                parallel_worker.train(request,path,path)
                self.assertIsNone(worker.call_args.kwargs['parallel']['target_episodes'])
                self.assertEqual(worker.call_args.args[2]['validation_repeats'],3)
                self.assertEqual(worker.call_args.args[0].finish_file,path/'finish')
                for bad in (dict(id='02',kind='screen'),dict(seed=29),dict(id='A01'),dict(algorithm='ppo')):
                    with self.subTest(bad=bad), self.assertRaises(ValueError):
                        parallel_worker.train(dict(request,task=dict(task,**bad)),path,path)

    def test_early_result_is_a_checkpoint_and_training_continues_past_15000(self):
        protocol = scientific_protocol()
        protocol['max_episodes']['parent'] = None
        selection = Selection('parent',protocol)
        for episode in range(0,15300,100):
            selection.add(episode,20,f'cp{episode}')
            self.assertIsNone(selection.terminal())
        self.assertEqual(selection.early_stop['episode'],0)
        self.assertIsNotNone(selection.early_stop['trigger_episode'])

    def test_promoted_parent_must_be_the_compatible_terminal_controller(self):
        protocol = scientific_protocol()
        protocol['max_episodes']['parent'] = 1000
        with tempfile.TemporaryDirectory() as work:
            p = Path(work)
            cp = p/'checkpoints'/'final_1'
            cp.mkdir(parents=True)
            config = p/'controller.ini'
            config.write_text('fixture')
            task = dict(map='grid',flow=3000.,seed=11,parent=str(cp),parent_task_id='19',starting_episode=1000)
            meta = dict(network='grid',controller='dql',seed=11,stage='parent',method='baseline',pilot=False,
                        source='source',runtime='runtime',validation_hash='v',parents={},config_hash=file_hash(config),
                        protocol=protocol,parallel=dict(task_id='19',kind='screen',demand_veh_h=3000.,episode_offset=0))
            (p/'manifest.json').write_text(json.dumps(meta))
            (p/'references.json').write_text(json.dumps(dict(roles=dict(final=cp.name))))
            result = dict(status='max_budget_reached',final_checkpoint=cp.name,
                          completed_episodes=1000,cumulative_episodes=1000)
            (p/'result.json').write_text(json.dumps(result))
            with patch('experiments.runner.fingerprint',return_value='source'), \
                    patch('experiments.runtime.identity',return_value='runtime'), \
                    patch('experiments.checkpoint.inspect_checkpoint',return_value={
                        'kind':'full','signatures':{'controller':{}},'parents':{},'hash':'bytes'}):
                def verify(**overrides):
                    return parallel_worker.dqn_parent_history(dict(task,**overrides),config,'v',protocol,False)
                self.assertEqual(verify()['stages'][0]['hash'],'bytes')
                for overrides in (dict(flow=5000.),dict(seed=101),dict(parent_task_id='07'),dict(starting_episode=0)):
                    with self.subTest(**overrides), self.assertRaises(ValueError):
                        verify(**overrides)
                result.update(completed_episodes=900,cumulative_episodes=900)
                (p/'result.json').write_text(json.dumps(result))
                with self.assertRaises(ValueError):
                    verify(starting_episode=900)

    def test_exploration_origin_alone_restarts_and_survives_full_restore(self):
        with tempfile.TemporaryDirectory() as work:
            env = FakeEnv('dql')
            ctrl = Controller(env,'dql',11)
            resumed = Controller(env,'dql',11)
            try:
                # Legacy checkpoints had no separate origin and used the global clock.
                old = ctrl.state()
                old.pop('exploration_start')
                old.update(scheduler_steps=1320000,learning_steps=1320000)
                ctrl.restore_state(old)
                self.assertAlmostEqual(ctrl.epsilon,.01)
                lr = ctrl.lr
                ctrl.exploration_start = ctrl.scheduler_steps
                self.assertEqual(ctrl.epsilon,1.)
                ctrl.scheduler_steps += 250000
                ctrl.learning_steps += 250000
                self.assertAlmostEqual(ctrl.epsilon,.505)
                cp = Path(work)/'cp'
                save_checkpoint(cp,{'controller':ctrl},{'episode':0})
                load_checkpoint(cp,{'controller':resumed})
                self.assertEqual((resumed.epsilon_steps,resumed.scheduler_steps,resumed.learning_steps),
                                 (250000,1570000,1570000))
                self.assertEqual((resumed.lr,resumed.epsilon),(lr,ctrl.epsilon))
                resumed.scheduler_steps += 250000
                self.assertAlmostEqual(resumed.epsilon,.01)
            finally:
                ctrl.close()
                resumed.close()
