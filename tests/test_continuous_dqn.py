import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.controller import Controller
from experiments import parallel_worker
from experiments.checkpoint import load_checkpoint, save_checkpoint
from experiments.core import file_hash
from experiments.protocol import scientific_protocol
from experiments.selection import Selection
from test_learning import FakeEnv


class ContinuousDQNTests(unittest.TestCase):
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
