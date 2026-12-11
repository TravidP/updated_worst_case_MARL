"""Temporal context, replay boundaries, and recurrent Q-learning regressions."""
import unittest
import numpy as np
from tf_compat import tf
from agents.dql import Replay
from agents.controller import Controller
from agents.recurrent import compact_lstm, window_lstm
from test_learning import FakeEnv


class RecurrentDQLTests(unittest.TestCase):
    def test_replay_truncation_padding_and_wraparound(self):
        replay = Replay(5, [1])
        for step in range(8):
            replay.add([[step]], [0], [step], [[step + 1]], False, episode_boundary=step == 4)
        # Retained chronological values: 3, 4 (time limit), 5, 6, 7.
        batch = replay.sequences(0, [4, 0, 2, 3], 4)
        np.testing.assert_array_equal(batch['obs'][:, :, 0],
                                      [[0, 0, 3, 4], [0, 0, 0, 5], [0, 5, 6, 7], [0, 0, 0, 3]])
        np.testing.assert_array_equal(batch['mask'],
                                      [[0, 0, 1, 1], [0, 0, 0, 1], [0, 1, 1, 1], [0, 0, 0, 1]])
        np.testing.assert_array_equal(batch['next_obs'][:, :, 0],
                                      [[0, 3, 4, 5], [0, 0, 5, 6], [5, 6, 7, 8], [0, 0, 3, 4]])
        np.testing.assert_array_equal(batch['terminal'], [False] * 4)

    def test_legacy_replay_migrates_time_limits_and_rejects_unknown_schema(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            index = dict(capacity=3, size=3, cursor=1)
            (path/'index.json').write_text(json.dumps(index))
            np.savez_compressed(path/'0_0.npz', obs=[[3], [1], [2]], next_obs=[[4], [2], [3]],
                                action=[0,0,0], reward=[0,0,0], terminal=[False,False,True])
            replay = Replay(3, [1])
            replay.load(path)
            batch = replay.sequences(0, [0,2], 3)
            np.testing.assert_array_equal(batch['mask'], [[0,0,1],[0,1,1]])
            np.testing.assert_array_equal(batch['terminal'], [False,False])
            replay.save(path/'v2')
            restored = Replay(3, [1])
            restored.load(path/'v2')
            np.testing.assert_array_equal(restored.arrays[0]['episode_boundary'], [False,False,True])
            (path/'index.json').write_text(json.dumps(dict(index, schema=99)))
            with self.assertRaisesRegex(ValueError, 'schema'):
                replay.load(path)

    def test_batched_gates_match_existing_lstm_and_ignore_padding(self):
        with tf.Graph().as_default():
            xs = tf.placeholder(tf.float32, [None, 4, 3])
            mask = tf.placeholder(tf.float32, [None, 4])
            result = window_lstm(xs, mask, 2, 'shared')
            with tf.variable_scope(tf.get_variable_scope(), reuse=True):
                expected, _ = compact_lstm(xs[0, 2:], tf.zeros([2]), tf.zeros([4]), 'shared')
            gradient = tf.gradients(tf.reduce_sum(result), xs)[0]
            with tf.Session() as sess:
                sess.run(tf.global_variables_initializer())
                values = np.arange(12, dtype=np.float32).reshape(1, 4, 3) / 12
                actual, legacy, grad = sess.run([result, expected, gradient],
                    {xs: values, mask: [[0, 0, 1, 1]]})
                np.testing.assert_allclose(actual[0], legacy[-1], rtol=1e-6, atol=1e-7)
                np.testing.assert_array_equal(grad[:, :2], 0.)
                self.assertGreater(np.linalg.norm(grad[:, 2]), 0.)

    def test_double_q_uses_online_argmax_with_separate_target_and_multiple_batches(self):
        for architecture in ('fc_fc', 'fc_lstm', 'fc_fc_lstm'):
            with self.subTest(architecture=architecture):
                env = FakeEnv('dql')
                c = env.config['MODEL_CONFIG']
                c.update({'double_q': 'true', 'q_architecture': architecture,
                          'sequence_length':'1' if architecture == 'fc_fc' else '3',
                          'updates_per_trigger':'2'})
                model = Controller(env, 'dql', 11)
                try:
                    obs = [np.zeros(4, np.float32)] * 2
                    p = model.policies[0]
                    for _ in range(4):
                        d = model.act(obs, env, True)
                        model.observe(obs, d, [0,0], obs, False, True)
                    self.assertEqual(model.minibatch_updates, 2)
                    data = model.replay.sequences(0, [0], model.sequence_length)
                    # No observation contribution. Online selects action zero;
                    # target Q for action zero is lower than target max.
                    with model.graph.as_default():
                        for variables, bias in [(model.online, [4.,1.]), (model.target,[2.,7.])]:
                            scope = [v for v in variables if v.name.startswith('agent0/')]
                            model.sess.run([tf.assign(v, tf.zeros_like(v)) for v in scope])
                            model.sess.run(tf.assign(next(v for v in scope if v.name.endswith('/q/bias:0')), bias))
                    target = model.sess.run(p['target'], {p[k]:v for k,v in data.items()})
                    np.testing.assert_allclose(target, [model.gamma*2.])
                    data['terminal'][:] = True
                    target = model.sess.run(p['target'], {p[k]:v for k,v in data.items()})
                    np.testing.assert_array_equal(target, [0.])
                finally:
                    model.close()

    def test_ddqn_widths_and_cadences_restore_full_learner(self):
        from pathlib import Path
        import tempfile
        from experiments.checkpoint import save_checkpoint, load_checkpoint

        for width, second, interval, batches in ((128,64,4,1), (32,32,4,1), (64,64,20,5), (64,64,120,30)):
            with self.subTest(width=width, interval=interval), tempfile.TemporaryDirectory() as work:
                env = FakeEnv("dql")
                cfg = env.config["MODEL_CONFIG"]
                cfg.update({"q_architecture":"fc_fc", "double_q":"true", "sequence_length":"1",
                                "num_fw":str(width), "update_interval":str(interval), "updates_per_trigger":str(batches)})
                if second != width:
                    cfg["num_fw2"] = str(second)
                learner = Controller(env, "dql", 11)
                resumed = Controller(env, "dql", 11)
                try:
                    for variables in (learner.online, learner.target):
                        weights = next(v for v in variables if v.name.endswith("/fc2/w:0"))
                        self.assertEqual(weights.shape.as_list(), [width, second])
                    obs = [np.ones(4, np.float32)] * 2
                    for _ in range(interval):
                        action = learner.act(obs, env, True)
                        learner.observe(obs, action, [-1,-2], obs, False, True)
                    self.assertEqual(learner.minibatch_updates, batches)
                    path = Path(work)/"checkpoint"
                    save_checkpoint(path, {"controller":learner}, {"episode":1})
                    load_checkpoint(path, {"controller":resumed})
                    self.assertEqual(resumed.minibatch_updates, batches)
                    self.assertEqual(resumed.replay.size, learner.replay.size)
                    for a,b in zip(learner.sess.run(learner.variables), resumed.sess.run(resumed.variables)):
                        np.testing.assert_array_equal(a,b)
                finally:
                    learner.close()
                    resumed.close()

    def test_time_limit_bootstraps_and_true_terminal_cuts_target(self):
        env = FakeEnv('dql')
        env.config['MODEL_CONFIG']['sequence_length'] = '3'
        model = Controller(env, 'dql', 9001)
        try:
            for step in range(5):
                obs = [np.full(4, step + 1, np.float32)] * 2
                decision = model.act(obs, env, True)
                model.observe(obs, decision, [-2, -3], obs, step == 4, True)
            p = model.policies[0]
            batch = model.replay.sequences(0, [4], 3)
            np.testing.assert_array_equal(batch['obs'][0], model.history[0])
            self.assertFalse(batch['terminal'][0])
            self.assertTrue(model.replay.arrays[0]['episode_boundary'][4])
            with model.graph.as_default():
                variables = [v for v in model.target if v.name.startswith('agent0/')]
                model.sess.run([tf.assign(v, tf.zeros_like(v)) for v in variables])
                bias = next(v for v in variables if v.name.endswith('/q/bias:0'))
                model.sess.run(tf.assign(bias, [2.,2.]))
            feed = {p[k]: v for k, v in batch.items()}
            target = model.sess.run(p['target'], feed)
            np.testing.assert_allclose(target, batch['reward'] + model.gamma * 2.)
            self.assertTrue(any('/lstm/wh' in v.name for v in model.online))
            model.assert_finite()
            decision = model.act(obs, env, True)
            self.assertEqual(len(model.history[0]), 1)
            model.observe(obs, decision, [-2,-3], obs, True, True, terminal=True)
            batch = model.replay.sequences(0, [5], 3)
            np.testing.assert_array_equal(batch['mask'], [[0.,0.,1.]])
            self.assertTrue(batch['terminal'][0])
            np.testing.assert_array_equal(model.sess.run(p['target'], {p[k]: v for k,v in batch.items()}),
                                          batch['reward'])
            model.reset()
            self.assertEqual(model.history, [[], []])
            model.act(obs, env, False)
            self.assertEqual(len(model.history[0]), 1)
        finally:
            model.close()


if __name__ == '__main__':
    unittest.main()
