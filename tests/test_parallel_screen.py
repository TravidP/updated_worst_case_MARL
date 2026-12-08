"""The production screen and its short smoke use the same ten validation milestones."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import parallel_worker
from experiments.checkpoint import Checkpoints
from experiments.selection import Selection


class LongScreenTests(unittest.TestCase):
    def run_protocol(self, target, smoke):
        task = dict(id='22', kind='screen', map='monaco', algorithm='ddqn',
                    seed=11, flow=2383.3333, group='D')
        req = dict(task=task,target_episodes=target,smoke=smoke)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(parallel_worker, 'configure_model'), \
                patch('experiments.validation.load_manifest', return_value=({'scenarios': []}, 'orig')), \
                patch('experiments.runner._run') as worker:
            parallel_worker.train(req, Path(tmp), Path(tmp))
            return worker.call_args.args[2], worker.call_args.kwargs['parallel']

    def test_long_screen(self):
        prod, spec = self.run_protocol(1000, False)
        self.assertEqual((prod['validation_every'], prod['validation_repeats'],
                          prod['max_episodes']['parent'], spec['target_episodes']),
                         (100,3,1000,1000))
        with self.assertRaisesRegex(ValueError, 'expected 1000'):
            self.run_protocol(100, False)

    def test_smoke_mirrors_ten_milestones(self):
        smoke, spec = self.run_protocol(10, True)
        self.assertEqual((smoke['validation_every'], smoke['validation_repeats'],
                          smoke['max_episodes']['parent'],spec['target_episodes']), (1,1,10,10))

    def test_selection_recovered_from_old_short_horizon(self):
        protocol, _ = self.run_protocol(1000,False)
        selection = Selection('parent',protocol)
        for episode in range(10,101,10):
            selection.add(episode,1./episode,'v'+str(episode))
        restored = Selection('parent',protocol,selection.state())
        self.assertIsNone(restored.terminal())
        for episode in range(200,1001,100):
            restored.add(episode,1./episode,'v'+str(episode))
            self.assertEqual(restored.terminal(),'max_budget_reached' if episode==1000 else None)
        self.assertEqual(len(restored.history),19)
        self.assertEqual(restored.best['episode'],1000)

    def test_reopening_preserves_full_recovery_and_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=Checkpoints(tmp)
            data=dict(latest=['r100','f100'],roles={'latest':'f100','final':'f100',
                      'final_inference':'v100','best':'b90','best_inference':'v90'},
                      pins=['f100'],window=['v100'])
            store.index.write_text(json.dumps(data))
            store.clear_terminal_roles()
            expected=dict(data,roles={k:v for k,v in data['roles'].items() if not k.startswith('final')})
            self.assertEqual(store.read(), expected)
            store.clear_terminal_roles()
            self.assertEqual(store.read(), expected)


if __name__ == '__main__':
    unittest.main()
