import gzip
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.metrics import EpisodeMetrics
from experiments.route_transformer_rollout import budget, choices, count_limits, rollout, vehicles_for_window
from experiments.route_transformer_worker import repair_tail


class Sensor:
    topology = SimpleNamespace(pairs=[('a','b'), ('a','c')], routes=[('a','b'), ('a','c')])

    def __init__(self, env):
        self.env = env
        self.decision_time = None

    def snapshot(self, fractions):
        return tuple(fractions)

    def record_policy(self, probabilities):
        self.decision_time = self.env.cur_sec


class Environment:
    network = 'grid'

    def reset_episode(self, seed, evaluation, horizon):
        self.cur_sec = 0
        self.scheduled = 0
        self.metrics = EpisodeMetrics(['lane'])
        self.sensor.decision_time = None
        self.horizon = horizon
        return ()

    def inject(self, vehicles):
        self.scheduled += len(vehicles)
        for v in vehicles:
            assert self.cur_sec <= v['depart'] < self.cur_sec + 120

    def step(self, actions):
        for _ in range(5):
            self.cur_sec += 1
            self.metrics.add(self.cur_sec, [self.cur_sec], inserted=0, completed=0)
        return (), [], self.cur_sec == self.horizon


class Model:
    def act(self, state, feasible, rng):
        n = int(rng.choice(feasible))
        indices = rng.randint(2, size=n)
        self.last_action_info = dict(od_logp=np.full(n, -np.log(2)), count_logp=-np.log(len(feasible)),
                                      count_entropy=np.log(len(feasible)), od_entropy=np.log(2))
        return n, indices, 0.

    def update(self, trajectory):
        self.updates += 1
        self.trajectory = trajectory
        return {'actor_loss':0.1}


class RolloutTests(unittest.TestCase):
    def test_strata_permutation_and_repeated_origins(self):
        seeds = dict(times=102, permutation=103, speeds=104)
        chosen = np.tile([0,1], 40)
        a = vehicles_for_window(Sensor.topology, chosen, 240, seeds)
        self.assertEqual(a, vehicles_for_window(Sensor.topology, chosen, 240, seeds))
        self.assertEqual([int((r['depart']-240)/1.5) for r in a], list(range(80)))
        self.assertEqual(len({r['id'] for r in a}), 80)
        self.assertEqual(sum(r['destination']=='c' for r in a), 40)
        self.assertTrue(all(r['speed_factor'] > 0 for r in a))
        b = vehicles_for_window(Sensor.topology, chosen, 240, dict(seeds, permutation=901))
        self.assertEqual([r['depart'] for r in a], [r['depart'] for r in b])
        self.assertNotEqual([r['id'] for r in a], [r['id'] for r in b])

    def test_budgets_and_exhaustion(self):
        for flow, bounds in [(3000.,(70,130)), (2383.3333,(56,103))]:
            self.assertEqual(count_limits(flow), bounds)
            history = [budget(flow,i) for i in range(11)]
            self.assertEqual(sum(history), round(11*flow/6))
            for total in history:
                for branch in [min,max]:
                    remaining = total
                    for i in range(5,0,-1):
                        valid = choices(remaining, i, bounds)
                        if i==1:
                            self.assertEqual(valid,[remaining])
                        remaining -= branch(valid)
                    self.assertEqual(remaining,0)

    def test_fifty_five_window_update_and_validation(self):
        env = Environment()
        env.sensor = Sensor(env)
        ctrl = SimpleNamespace(reset=lambda:None, act=lambda *a:([],[],[]), rng=SimpleNamespace(rng={}))
        model = Model()
        model.updates = 0
        records = []
        first = rollout(env,ctrl,env.sensor,model,1234,6600,3000.,learn=True,
                        on_window=lambda row,_:records.append(row))
        echoed = rollout(env,ctrl,env.sensor,model,1234,6600,3000.)
        self.assertEqual(model.updates,1)
        self.assertEqual(len(model.trajectory),55)
        self.assertEqual(first['traffic_hash'], echoed['traffic_hash'])
        self.assertEqual(first['scheduled'],5500)
        self.assertEqual(first['mean_queue'],3300.5)
        self.assertIsNone(records[0]['source_policy_seconds'])
        self.assertEqual(records[1]['source_policy_seconds'],115)
        self.assertEqual(records[0]['mean_queue'],60.5)
        self.assertTrue(all(records[i]['remaining']==0 for i in range(4,55,5)))
        self.assertTrue(all(len(records[i]['feasible_counts'])==1 for i in range(4,55,5)))

    def test_truncated_last_gzip_member(self):
        with tempfile.TemporaryDirectory() as dirname:
            path = Path(dirname)/'stream.jsonl.gz'
            head=gzip.compress(b'{"episode":1}\n')
            next_record=gzip.compress(b'{"episode":2}\n')
            path.write_bytes(head+next_record+gzip.compress(b'partial')[:-3])
            repair_tail(path, len(head))
            self.assertEqual(path.read_bytes(), head+next_record)


if __name__ == '__main__':
    unittest.main()
