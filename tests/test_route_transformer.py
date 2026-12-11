"""Tests for static passenger topology, masked route actions and the actual learner."""
import unittest
from collections import deque
from types import SimpleNamespace
import numpy as np

from agents.route_transformer import RouteTransformer, route_cls
from envs.route_observation import RoadGraph, RouteObservation
from experiments.protocol import ROOT
from tf_compat import tf


class RoutePolicyTests(unittest.TestCase):
    def test_map_graph_contracts(self):
        for m, target in [('grid', (120, 180, 320, 320)), ('monaco', (270, 307, 432, 400))]:
            g = RoadGraph(ROOT / 'assets' / m / 'network.net.xml')
            self.assertEqual((len(g.roads), len(g.lanes), len(g.signals), len(g.turns)), target)
            self.assertTrue(np.all(g.static > 0))

    def test_conditional_probabilities_and_learning(self):
        g = SimpleNamespace(roads=['a','b','c'], turns=[(0,1),(0,2),(1,2)],
                            road_index={'a':0, 'b':1, 'c':2}, conn_turn=np.array([0,1,1,2]),
                            origins=['a','b'], pairs=[('a','b'),('a','c'),('b','c')],
                            route_tokens=[[0,3,1],[0,4,2],[1,5,2]],
                            route_attributes=np.ones((3,2), np.float32), signature='test')
        model = RouteTransformer(g, 'grid', 101, count_range=(2,4))
        try:
            rng = np.random.RandomState(71)
            rows = []
            for reward in [3., 12., 81.]:
                state = (rng.normal(size=(3,20)),rng.normal(size=(4,15)),[1.,1.,.5])
                feasible = (2,4) if not rows else (3,)
                n, ids, v = model.act(state, feasible, rng)
                self.assertIn(n, feasible)
                self.assertEqual(n, len(ids))
                self.assertTrue(np.all((ids >= 0) & (ids < 3)))
                logj, logc, logn = model.sess.run([model.od_logp, model.conditional_logp, model.count_logp],
                                                  model._feed(state, feasible))
                self.assertAlmostEqual(np.exp(logj).sum(), 1., places=6)
                np.testing.assert_allclose(np.exp(logc)[:2].sum(), 1., atol=1e-6)
                self.assertEqual(logc[2], 0.)
                np.testing.assert_allclose(np.exp(logn).sum(), 1., atol=1e-6)
                np.testing.assert_allclose(model.last_action_info['od_logp'], logj[ids], atol=1e-6)
                rows.append((state, feasible, n, ids, v, reward))
            before = model.sess.run(model.trainable)
            metrics = model.update(rows)
            self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
            self.assertGreater(metrics['grad_norm'], 0.)
            self.assertEqual(model.macro_steps, 3)
            self.assertEqual(model.updates, 1)
            after = model.sess.run(model.trainable)
            self.assertTrue(any('/route/' in '/' + p.name and not np.array_equal(a,b)
                                for p, a, b in zip(model.trainable, before, after)))
        finally:
            model.close()

    def test_nominal_standardization_zero_fills_invalid_speed(self):
        sensor = RouteObservation.__new__(RouteObservation)
        sensor.normalization = None
        r = np.zeros((2,20), np.float32)
        r[:, 18:] = 1.
        r[0, 6:9] = [9.,8.,1.]
        r[0, 15:18] = 1.
        c = np.zeros((2,15), np.float32)
        c[:, 14] = 1.
        stats = sensor.fit_normalization([(r, c, [1.,1.,1.])])
        self.assertEqual(stats['road'][0][6], 9.)
        sensor._standardize(r, c)
        self.assertTrue(np.all(r[:, 6:9] == 0.))
        self.assertTrue(np.isfinite(r).all())

    def test_signal_and_speed_history_when_road_was_empty(self):
        sensor = RouteObservation.__new__(RouteObservation)
        sensor.topology = SimpleNamespace(roads=['r'], signals=[('j', 2), ('', -1)],
                                          static=[[120.,15.,1.]])
        sensor.history, sensor.normalization = deque(maxlen=60), None
        sensor.controlled = np.array([True, False])
        sensor.initial_lights = np.array([3, -1])
        sensor.decision_time = None
        sensor.green_prob = np.zeros((2,2))
        cold_r, cold_c, _ = sensor.snapshot([1,1,1])
        self.assertEqual(cold_c[0,8], 1)
        self.assertFalse(cold_r[:,15:].any())
        self.assertFalse(cold_c[:,13].any())
        sensor.history.extend([
            (np.array([[0,0,0,0]]), np.array([[0,0],[0,0]]), np.array([0,-1])),
            (np.array([[2,1,12,.1]]), np.array([[2,1],[2,1]]), np.array([2,-1])),
            (np.array([[1,0,8,.2]]), np.array([[1,0],[1,0]]), np.array([1,-1]))])
        sensor.decision_time = 0
        sensor.green_prob[0] = [.4,.1]
        r, c, _ = sensor.snapshot([.8,.8,.8])
        np.testing.assert_allclose(r[0,6:9], [8,10,0])
        np.testing.assert_allclose(r[0,15:20], [1,1,0,.05,1])
        np.testing.assert_allclose(c[0,3:5], [.4,.1])
        np.testing.assert_allclose(c[0,5:14], [0,1,0,0,0,1/3,1/3,1,1])
        self.assertFalse(c[1,3:14].any())

    def test_ragged_cls_matches_full_self_attention_with_padding_excluded(self):
        rng = np.random.RandomState(503)
        roads = rng.normal(size=(3,64)).astype(np.float32)
        turns = rng.normal(size=(2,64)).astype(np.float32)
        seqs = [[0, 3, 1, 4, 2], [1, 4, 2]]
        graph = tf.Graph()
        with graph.as_default():
            tf.set_random_seed(15)
            actual = route_cls(tf.constant(roads), tf.constant(turns), seqs)
            params = {v.name.split(':')[0]: v for v in tf.trainable_variables()}
            init = tf.global_variables_initializer()
        config = tf.ConfigProto(intra_op_parallelism_threads=1, inter_op_parallelism_threads=1)
        with tf.Session(graph=graph, config=config) as sess:
            sess.run(init)
            outputs, weights = sess.run([actual, params])
        def layer_norm(x, prefix):
            centered = x - x.mean(-1, keepdims=True)
            y = centered / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-5)
            return y * weights[prefix + '/scale'] + weights[prefix + '/offset']
        dictionary = np.vstack([roads, turns])
        for i, seq in enumerate(seqs):
            types = [0] + [1 if j % 2 == 0 else 2 for j in range(len(seq))]
            x = np.vstack([weights['cls'], dictionary[seq]]) + weights['position'][:len(types)] + weights['type'][types]
            q = x @ weights['attention/query/kernel'] + weights['attention/query/bias']
            k, v = x @ weights['attention/key'], x @ weights['attention/value']
            heads = []
            for h in range(4):
                cols = slice(16*h, 16*h+16)
                logits = q[:, cols] @ k[:, cols].T / 4.
                a = np.exp(logits - logits.max(axis=1, keepdims=True))
                heads.append((a / a.sum(axis=1, keepdims=True)) @ v[:, cols])
            m = np.concatenate(heads, axis=1) @ weights['attention/output/kernel'] + weights['attention/output/bias']
            s = layer_norm(x + m, 'attention/norm')
            ff = np.maximum(0., s @ weights['ffn_hidden/kernel'] + weights['ffn_hidden/bias'])
            y = layer_norm(s + ff @ weights['ffn_output/kernel'] + weights['ffn_output/bias'], 'ffn_norm')
            np.testing.assert_allclose(outputs[i], y[0], atol=2e-6)


if __name__ == '__main__':
    unittest.main()
