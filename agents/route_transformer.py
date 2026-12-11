"""One-layer fixed-route Transformer policy for closed-loop OD demand generation."""
import numpy as np

from tf_compat import tf


def dense(x, width, name, activation=None):
    with tf.variable_scope(name):
        w = tf.get_variable('kernel', (x.shape.as_list()[-1], width),
                            initializer=tf.glorot_uniform_initializer())
        b = tf.get_variable('bias', (width,), initializer=tf.zeros_initializer())
        y = tf.matmul(x, w) + b
        return activation(y) if activation is not None else y


def layer_norm(x, name):
    with tf.variable_scope(name):
        scale = tf.get_variable('scale', [64], initializer=tf.ones_initializer())
        shift = tf.get_variable('offset', [64], initializer=tf.zeros_initializer())
        mean, var = tf.nn.moments(x, [-1], keep_dims=True)
        return (x - mean) * tf.rsqrt(var + 1e-5) * scale + shift


def head(x, width, name):
    with tf.variable_scope(name):
        return dense(dense(x, 64, 'hidden', tf.nn.relu), width, 'output')


def route_cls(road, turn, tokens):
    """Compute just the consumed row of the single Transformer layer.

    Each route has a single CLS query. K and V are linear, so projections of a
    repeated road/turn and of each position/type can be shared across routes.
    The ragged token list contains no padding. Its grouped softmax is exactly
    the first row of ordinary full-route self-attention.
    """
    hidden = 64
    heads = 4
    depth = hidden // heads
    routes = [[0] + [1 + i for i in seq] for seq in tokens]
    lengths = np.array([len(seq) for seq in routes])
    index = np.concatenate(routes).astype(np.int32)
    pos = np.concatenate([np.arange(length) for length in lengths]).astype(np.int32)
    rid = np.repeat(np.arange(len(routes), dtype=np.int32), lengths)
    position_type = np.where(np.arange(lengths.max()) % 2, 1, 2)
    position_type[0] = 0
    init = tf.random_normal_initializer(stddev=.02)
    cls = tf.get_variable('cls', [1, hidden], initializer=init)
    dictionary = tf.concat([cls, road, turn], axis=0)
    position = tf.get_variable('position', [len(position_type), hidden], initializer=init)
    types = tf.get_variable('type', [3, hidden], initializer=init)
    offset = position + tf.gather(types, position_type)
    first = cls + offset[:1]
    with tf.variable_scope('attention'):
        query = tf.reshape(dense(first, hidden, 'query'), [1, heads, depth])
        wk = tf.get_variable('key', [hidden, hidden], initializer=tf.glorot_uniform_initializer())
        wv = tf.get_variable('value', [hidden, hidden], initializer=tf.glorot_uniform_initializer())
        def scores(x):
            keys = tf.reshape(tf.matmul(x, wk), [-1, heads, depth])
            return tf.reduce_sum(query * keys, axis=2) / np.sqrt(float(depth))
        score = tf.gather(scores(dictionary), index) + tf.gather(scores(offset), pos)
        # Within each route, the four heads each normalize over its token positions.
        max_score = tf.math.segment_max(score, rid)
        weights = tf.exp(score - tf.gather(max_score, rid))
        weights = weights / tf.gather(tf.math.segment_sum(weights, rid), rid)
        values = tf.gather(tf.matmul(dictionary, wv), index) + tf.gather(tf.matmul(offset, wv), pos)
        weighted = tf.reshape(values, [-1, heads, depth]) * weights[:, :, None]
        mixed = tf.reshape(tf.math.segment_sum(weighted, rid), [-1, hidden])
        result = layer_norm(first + dense(mixed, hidden, 'output'), 'norm')
    ff = dense(dense(result, 256, 'ffn_hidden', tf.nn.relu), hidden, 'ffn_output')
    return layer_norm(result + ff, 'ffn_norm')


class RouteTransformer:
    def __init__(self, topology, network, seed, count_range=None):
        self.network = network
        self.training = True
        self.updates = 0
        self.macro_steps = 0
        self.last_action_info = None
        self.count_range = tuple(count_range or ((70, 130) if network == 'grid' else (56, 103)))
        self.minimum, self.maximum = self.count_range
        if not (0 < self.minimum <= self.maximum):
            raise ValueError('Invalid count bounds')
        self.pair_count = len(topology.pairs)
        self.pair_origin = np.array([topology.origins.index(o) for o, d in topology.pairs], np.int32)
        self.group_starts = np.r_[0, np.flatnonzero(np.diff(self.pair_origin)) + 1, self.pair_count]
        if (not np.array_equal(self.pair_origin[self.group_starts[:-1]], np.arange(len(topology.origins)))
                or np.any(np.diff(self.pair_origin) < 0)):
            raise ValueError('Expected reachable pairs grouped contiguously by origin')
        self.signature = dict(kind='od_route_transformer', version=1, network=network,
                              topology=topology.signature, count_range=list(self.count_range),
                              width=64, heads=4, ffn_width=256, route_layers=1, graph_layers=2,
                              observation='road20_connection15_global3_nominal_zscore',
                              reward='window_mean_queue_discount_one',
                              optimizer='episode_rmsprop_lr0.0005_decay0.99_eps1e-5_clip40')
        self.graph = tf.Graph()
        with self.graph.as_default(), tf.device('/cpu:0'):
            tf.set_random_seed(int(seed))
            self._policy(topology)
            self._learner()
            self.trainable = tf.trainable_variables()
            self.variables = tf.global_variables()
            self.inference_saver = tf.train.Saver(var_list=self.trainable, max_to_keep=0)
            self.saver = tf.train.Saver(var_list=self.variables, max_to_keep=0)
            config = tf.ConfigProto(intra_op_parallelism_threads=1, inter_op_parallelism_threads=1,
                                    device_count={'GPU': 0})
            self.sess = tf.Session(graph=self.graph, config=config)
            self.sess.run(tf.global_variables_initializer())

    def _policy(self, topology):
        nr, ne = len(topology.roads), len(topology.turns)
        self.road = tf.placeholder(tf.float32, [nr, 20], name='roads')
        self.conn = tf.placeholder(tf.float32, [len(topology.conn_turn), 15], name='connections')
        self.glob = tf.placeholder(tf.float32, [3], name='budget_and_time')
        self.mask = tf.placeholder(tf.bool, [self.maximum - self.minimum + 1], name='count_mask')
        h = dense(self.road, 64, 'road_project', tf.nn.relu)
        f = dense(self.conn, 64, 'connection_project', tf.nn.relu)
        turns = tf.math.unsorted_segment_mean(f, topology.conn_turn, ne)
        src, dst = np.asarray(topology.turns, np.int32).T
        for layer in (1, 2):
            upstream = tf.math.unsorted_segment_mean(tf.gather(h, src) + turns, dst, nr)
            downstream = tf.math.unsorted_segment_mean(tf.gather(h, dst) + turns, src, nr)
            h = dense(tf.concat([h, upstream, downstream], axis=1), 64, 'gnn%d' % layer, tf.nn.relu)
        summary = tf.concat([tf.reduce_mean(h, 0), tf.reduce_max(h, 0), self.glob], axis=0)[None, :]
        with tf.variable_scope('route'):
            route = route_cls(h, turns, topology.route_tokens)
        attrs = topology.route_attributes
        attrs = ((attrs - attrs.mean(axis=0)) / np.maximum(attrs.std(axis=0), 1e-6)).astype(np.float32)
        pair_first, pair_last = np.array([[topology.road_index[o], topology.road_index[d]]
                                          for o, d in topology.pairs], np.int32).T
        per_od = tf.concat([tf.gather(h, pair_first), tf.gather(h, pair_last), route, attrs], axis=1)
        dst_logits = tf.squeeze(head(per_od, 1, 'destination'), axis=1)
        group_max = tf.math.segment_max(dst_logits, self.pair_origin)
        shifted = dst_logits - tf.gather(group_max, self.pair_origin)
        log_z = tf.log(tf.math.segment_sum(tf.exp(shifted), self.pair_origin))
        self.conditional_logp = shifted - tf.gather(log_z, self.pair_origin)
        origin_road = tf.gather(h, [topology.road_index[o] for o in topology.origins])
        origin_input = tf.concat([origin_road, tf.tile(summary, [len(topology.origins), 1])], axis=1)
        self.origin_logp = tf.nn.log_softmax(tf.squeeze(head(origin_input, 1, 'origin'), axis=1))
        self.od_logp = tf.gather(self.origin_logp, self.pair_origin) + self.conditional_logp
        logits = head(summary, self.maximum - self.minimum + 1, 'count')[0]
        self.count_logp = tf.nn.log_softmax(tf.where(self.mask, logits, tf.fill(tf.shape(logits), -1e20)))
        self.od_entropy = -tf.reduce_sum(tf.exp(self.od_logp) * self.od_logp)
        self.count_entropy = -tf.reduce_sum(tf.exp(self.count_logp) * self.count_logp)
        self.value = tf.squeeze(head(summary, 1, 'critic'))

    def _learner(self):
        self.chosen = tf.placeholder(tf.int32, [], name='sampled_count_index')
        self.hist = tf.placeholder(tf.float32, [self.pair_count], name='realized_od_counts')
        self.adv = tf.placeholder(tf.float32, [], name='standardized_advantage')
        self.target = tf.placeholder(tf.float32, [], name='remaining_return')
        logp = self.count_logp[self.chosen] + tf.reduce_sum(self.hist * self.od_logp)
        actor = -self.adv * logp
        value_loss = .5 * tf.square(self.target - self.value)
        loss = actor + value_loss - .01 * (self.od_entropy + self.count_entropy)
        variables = tf.trainable_variables()
        gradients = [tf.convert_to_tensor(g) for g in tf.gradients(loss, variables)]
        # Accumulate unmodified gradients from individual windows. Clip only once,
        # after averaging the episode, before the one RMSProp optimizer step.
        sums = [tf.Variable(tf.zeros(v.shape), trainable=False, name='episode_gradient_%d' % i)
                for i, v in enumerate(variables)]
        self.zero = tf.group(*[s.assign(tf.zeros_like(s)) for s in sums])
        self.accumulate = tf.group(*[s.assign_add(tf.check_numerics(g, 'window gradient'))
                                     for s, g in zip(sums, gradients)])
        self.n_windows = tf.placeholder(tf.float32, [], name='trajectory_length')
        clipped, self.grad_norm = tf.clip_by_global_norm([s / self.n_windows for s in sums], 40.)
        opt = tf.train.RMSPropOptimizer(5e-4, decay=.99, epsilon=1e-5)
        self.optimize = opt.apply_gradients(zip(clipped, variables))
        self.metrics = dict(actor_loss=actor, value_loss=value_loss, loss=loss, od_entropy=self.od_entropy,
                            count_entropy=self.count_entropy, predicted_value=self.value)

    def _feed(self, state, feasible):
        r, c, g = state
        values = np.asarray(list(feasible), np.int32)
        if not len(values) or min(values) < self.minimum or max(values) > self.maximum:
            raise ValueError('Infeasible count outside model support')
        mask = np.zeros(self.maximum - self.minimum + 1, bool)
        mask[values - self.minimum] = True
        return {self.road: r, self.conn: c, self.glob: g, self.mask: mask}

    @staticmethod
    def _sample(logp, rng, size=None):
        p = np.exp(logp.astype(np.float64))
        return rng.choice(len(p), p=p/p.sum(), size=size)

    def act(self, state, feasible_counts, rng):
        fetch = [self.origin_logp, self.conditional_logp, self.count_logp, self.value,
                 self.od_entropy, self.count_entropy]
        origin, cond, counts, value, entropy_od, entropy_count = self.sess.run(
            fetch, self._feed(state, feasible_counts))
        count_index = self._sample(counts, rng)
        n = self.minimum + int(count_index)
        origins = self._sample(origin, rng, n)
        ids = np.empty(n, np.int32)
        for o in np.unique(origins):
            a, b = self.group_starts[o:o+2]
            selection = origins == o
            ids[selection] = a + self._sample(cond[a:b], rng, selection.sum())
        self.last_action_info = dict(count_logp=float(counts[count_index]),
                                     od_logp=(origin[origins] + cond[ids]).tolist(),
                                     od_entropy=float(entropy_od), count_entropy=float(entropy_count))
        return n, ids, float(value)

    def update(self, trajectory):
        if not trajectory:
            raise ValueError('Cannot update with no policy decisions')
        divisor = 3000. if self.network == 'grid' else 1000.
        rewards = np.array([t[5] for t in trajectory], np.float64)
        returns = np.cumsum(rewards[::-1])[::-1] / divisor
        advantages = returns - [t[4] for t in trajectory]
        normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        readings = []
        self.sess.run(self.zero)
        for row, target, adv in zip(trajectory, returns, normalized):
            state, feasible, n, ids, _, _ = row
            if len(ids) != n or n not in feasible or np.any(np.asarray(ids) < 0):
                raise ValueError('Action does not match stored policy support')
            feed = self._feed(state, feasible)
            feed.update({self.chosen: n - self.minimum, self.target: target, self.adv: adv,
                         self.hist: np.bincount(ids, minlength=self.pair_count)})
            values, _ = self.sess.run([self.metrics, self.accumulate], feed)
            readings.append(values)
        norm, _ = self.sess.run([self.grad_norm, self.optimize], {self.n_windows: len(trajectory)})
        self.sess.run(self.zero)
        self.macro_steps += len(trajectory)
        self.updates += 1
        result = {k: float(np.mean([m[k] for m in readings])) for k in readings[0]}
        result.update(grad_norm=float(norm), return_target=float(returns.mean()),
                      raw_reward_mean=float(rewards.mean()), raw_advantage_mean=float(advantages.mean()),
                      raw_advantage_std=float(advantages.std()), learning_rate=5e-4,
                      entropy_coef=.01, macro_steps=self.macro_steps, updates=self.updates)
        if not all(np.isfinite(v) for v in result.values()):
            raise FloatingPointError('Nonfinite route policy update')
        return result

    def state(self):
        return dict(updates=self.updates, macro_steps=self.macro_steps)

    def restore_state(self, state):
        self.updates = int(state['updates'])
        self.macro_steps = int(state['macro_steps'])

    def close(self):
        self.sess.close()
