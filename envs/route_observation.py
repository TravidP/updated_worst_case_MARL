"""Static passenger routes and causal, one-second SUMO observations for OD policies."""
from collections import deque
import xml.etree.ElementTree as ET

import numpy as np
import traci.constants as tc

from experiments.core import digest


def passenger(lane):
    allowed = lane.get('allow')
    return ((allowed is None or bool({'all', 'passenger'} & set(allowed.split())))
            and not {'all', 'passenger'} & set(lane.get('disallow', '').split()))


class RoadGraph:
    def __init__(self, path):
        net = ET.parse(path).getroot()
        self.roads = []
        self.lanes = []
        self.static = []
        self.lane_starts = []
        self.lane_lengths = []
        allowed = {l.get('id') for l in net.iter('lane') if passenger(l)}
        lane_ids = {(e.get('id'), l.get('index')): l.get('id')
                    for e in net.findall('edge') for l in e.findall('lane')}
        for edge in sorted(net.findall('edge'), key=lambda e: e.get('id')):
            if edge.get('function') not in (None, 'normal'):
                continue
            lanes = [l for l in edge.findall('lane') if l.get('id') in allowed]
            if not lanes:
                continue
            self.roads.append(edge.get('id'))
            self.lane_starts.append(len(self.lanes))
            lengths = [float(l.get('length')) for l in lanes]
            self.static.append([max(lengths), max(float(l.get('speed')) for l in lanes), len(lanes)])
            self.lanes.extend(l.get('id') for l in lanes)
            self.lane_lengths.extend(lengths)
        self.static = np.asarray(self.static, np.float32)
        self.lane_lengths = np.asarray(self.lane_lengths, np.float32)
        self.lane_starts = np.asarray(self.lane_starts, np.int32)
        self.length_sums = np.add.reduceat(self.lane_lengths, self.lane_starts)
        road_ids = {road: i for i, road in enumerate(self.roads)}
        lane_indices = {lane: i for i, lane in enumerate(self.lanes)}
        conns = []
        for c in net.findall('connection'):
            a, b = c.get('from'), c.get('to')
            if a not in road_ids or b not in road_ids:
                continue
            src, dst = lane_ids[a, c.get('fromLane')], lane_ids[b, c.get('toLane')]
            if src not in allowed or dst not in allowed or (c.get('via') and c.get('via') not in allowed):
                continue
            conns.append((road_ids[a], road_ids[b], lane_indices[src], lane_indices[dst],
                          c.get('tl', ''), int(c.get('linkIndex', -1))))
        conns.sort()
        self.turns = sorted({(a, b) for a, b, _, _, _, _ in conns})
        self.turn_index = {pair: i for i, pair in enumerate(self.turns)}
        self.conn_turn = np.array([self.turn_index[a, b] for a, b, *_ in conns], np.int32)
        self.source_lane = np.array([c[2] for c in conns], np.int32)
        self.signals = [(c[4], c[5]) for c in conns]
        self.road_index = road_ids


class RouteTopology(RoadGraph):
    def __init__(self, env):
        if env.cur_sec != 0 or env.scheduled:
            raise ValueError('Build passenger routes on an empty network')
        super().__init__(env.net_file)
        od = {(o, d) for g in env.groups for o, d, rate in g['rows'] if rate > 0}
        self.origins = sorted({o for o, _ in od})
        self.destinations = sorted({d for _, d in od})
        outgoing = {r: [] for r in range(len(self.roads))}
        for a, b in self.turns:
            outgoing[a].append(b)
        self.pairs, self.routes = [], []
        self.route_tokens, self.route_attributes = [], []
        for o in self.origins:
            origin = self.road_index[o]
            stack, reachable = [origin], {origin}
            while stack:
                for nxt in outgoing[stack.pop()]:
                    if nxt not in reachable:
                        reachable.add(nxt)
                        stack.append(nxt)
            for d in self.destinations:
                if d == o or self.road_index[d] not in reachable:
                    continue
                route = env.sim.simulation.findRoute(o, d, vType='type1')
                if not route.edges:
                    continue
                roads = [self.road_index[r] for r in route.edges]
                tokens = [roads[0]]
                for a, b in zip(roads, roads[1:]):
                    tokens.extend((len(self.roads) + self.turn_index[a, b], b))
                self.pairs.append((o, d))
                self.routes.append(tuple(route.edges))
                self.route_tokens.append(tokens)
                self.route_attributes.append([float(route.length), float(route.travelTime)])
        self.route_attributes = np.asarray(self.route_attributes, np.float32)
        self.signature = digest(dict(roads=self.roads, turns=self.turns, signals=self.signals,
                                     pairs=self.pairs, routes=self.routes, metrics=self.route_attributes.tolist()))
        expected = {'grid': (120, 320, 320, 3112), 'monaco': (270, 432, 400, 2072)}
        counts = len(self.roads), len(self.signals), len(self.turns), len(self.pairs)
        if counts != expected[env.network]:
            raise ValueError('Unexpected passenger topology for {}: {}'.format(env.network, counts))


LANE_VARIABLES = (tc.LAST_STEP_VEHICLE_NUMBER, tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
                  tc.LAST_STEP_MEAN_SPEED, tc.LAST_STEP_OCCUPANCY)


class RouteObservation:
    def __init__(self, env):
        self.env = env
        self.topology = RouteTopology(env)
        self.normalization = None
        self.history = deque(maxlen=60)
        self.signal_rows = {}
        for node in env.node_names:
            rows = [(i, idx) for i, (name, idx) in enumerate(self.topology.signals) if name == node]
            if not rows:
                continue
            indices, links = np.asarray(rows, np.int32).T
            phases = [env.phase_map.get_phase(env.nodes[node].phase_id, a)
                      for a in range(env.nodes[node].n_a)]
            colors = np.array([list(phase) for phase in phases])[:, links]
            self.signal_rows[node] = (indices, links, colors == 'G', colors == 'g')
        env.route_observation = self
        self.reset()

    def reset(self):
        self.history.clear()
        sim = self.env.sim
        self.decision_time = None
        self.green_prob = np.zeros((len(self.topology.signals), 2), np.float32)
        self.controlled = np.array([bool(tl) for tl, _ in self.topology.signals])
        for lane in self.topology.lanes:
            sim.lane.subscribe(lane, LANE_VARIABLES)
        for node in self.signal_rows:
            sim.trafficlight.subscribe(node, [tc.TL_RED_YELLOW_GREEN_STATE])
        self.initial_lights = self._lights()

    def _lights(self):
        readings = self.env.sim.trafficlight.getAllSubscriptionResults()
        # 0..4 encode G/g/y/r/other. -1 is an uncontrolled connection.
        result = np.full(len(self.topology.signals), -1, np.int8)
        colors = {'G': 0, 'g': 1, 'y': 2, 'r': 3}
        for node, (rows, links, _, _) in self.signal_rows.items():
            value = readings[node][tc.TL_RED_YELLOW_GREEN_STATE]
            result[rows] = np.asarray([colors.get(ch, 4) for ch in value], np.int8)[links]
        return result

    def record_policy(self, probabilities):
        if len(probabilities) != len(self.env.node_names):
            raise ValueError('One native policy row is required per signal')
        for node, p in zip(self.env.node_names, probabilities):
            if node in self.signal_rows:
                rows, _, protected, permissive = self.signal_rows[node]
                self.green_prob[rows, 0] = p @ protected
                self.green_prob[rows, 1] = p @ permissive
        self.decision_time = self.env.cur_sec

    def sample(self):
        g = self.topology
        data = self.env.sim.lane.getAllSubscriptionResults()
        lanes = np.asarray([[data[l][var] for var in LANE_VARIABLES] for l in g.lanes], np.float32)
        summed = np.add.reduceat(lanes[:, :2], g.lane_starts, axis=0)
        speed_sum = np.add.reduceat(lanes[:, 2] * lanes[:, 0], g.lane_starts)
        speed = speed_sum / np.maximum(summed[:, 0], 1)
        occupancy = np.add.reduceat(lanes[:, 3] * g.lane_lengths, g.lane_starts) / (100 * g.length_sums)
        roads = np.column_stack((summed, speed, occupancy))
        self.history.append((roads, lanes[g.source_lane, :2], self._lights()))

    def snapshot(self, global_state):
        g = self.topology
        roads = np.zeros((len(g.roads), 20), np.float32)
        conns = np.zeros((len(g.signals), 15), np.float32)
        roads[:, 12:15] = g.static
        conns[:, 3:5] = self.green_prob
        conns[:, 12] = self.controlled
        conns[:, 13] = self.controlled & (self.decision_time is not None)
        current_lights = self.initial_lights
        if self.history:
            road_history, lane_history, light_history = zip(*self.history)
            h = np.asarray(road_history)
            first, last = h[0], h[-1]
            roads[:, 0:12:3] = last
            roads[:, 1:12:3] = h.mean(axis=0)
            roads[:, 2:12:3] = last - first
            valid_speed = h[:, :, 0] > 0
            roads[:, 7] = h[:, :, 2].sum(axis=0) / np.maximum(1, valid_speed.sum(axis=0))
            roads[:, 15] = valid_speed[-1]
            roads[:, 16] = valid_speed.any(axis=0)
            roads[:, 17] = valid_speed[-1] & valid_speed[0] & (len(h) >= 2)
            roads[:, 8] *= roads[:, 17]
            roads[:, 18] = len(h) / 60.
            roads[:, 19] = len(h) >= 2
            conns[:, :2] = lane_history[-1]
            conns[:, 2] = lane_history[-1][:, 1] - lane_history[0][:, 1]
            lights = np.asarray(light_history)
            current_lights = lights[-1]
            conns[:, 10] = (lights == 0).mean(axis=0)
            conns[:, 11] = (lights == 1).mean(axis=0)
            conns[:, 14] = len(h) / 60.
        conns[:, 5:10] = current_lights[:, None] == np.arange(5)
        if self.normalization is not None:
            self._standardize(roads, conns)
        return roads, conns, np.asarray(global_state, np.float32)

    @staticmethod
    def _valid(r, c):
        road = np.ones(r.shape, bool)
        road[:, :12] = (r[:, 18] > 0)[:, None]
        road[:, [2, 5, 8, 11]] &= (r[:, 19] > 0)[:, None]
        road[:, 6:9] = r[:, 15:18] > 0
        connection = np.ones(c.shape, bool)
        connection[:, :2] = (c[:, 14] > 0)[:, None]
        connection[:, 2] = c[:, 14] >= 2/60.
        return road, connection

    def fit_normalization(self, states):
        if self.normalization is not None:
            raise ValueError('Fit normalization using unscaled nominal data')
        states = list(states)
        if not states:
            raise ValueError('Missing nominal observations')
        road = np.concatenate([s[0] for s in states], axis=0)
        conn = np.concatenate([s[1] for s in states], axis=0)
        valid_r, valid_c = self._valid(road, conn)
        result = {}
        for key, x, mask, columns in [('road', road, valid_r, self.road_columns),
                                       ('connection', conn, valid_c, self.connection_columns)]:
            means, std = [], []
            for col in columns:
                values = x[mask[:, col], col].astype(np.float64)
                means.append(float(values.mean()) if len(values) else 0.)
                std.append(max(float(values.std()), 1e-6) if len(values) else 1.)
            result[key] = [means, std]
        self.set_normalization(result)
        return self.normalization

    # Occupancy, probabilities, validity and coverage are already dimensionless.
    road_columns = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14]
    connection_columns = [0, 1, 2]

    def set_normalization(self, stats):
        for name, cols in [('road', self.road_columns), ('connection', self.connection_columns)]:
            x = np.asarray(stats[name])
            if x.shape != (2, len(cols)) or not np.isfinite(x).all() or (x[1] <= 0).any():
                raise ValueError('Invalid normalization for ' + name)
        self.normalization = {k: np.asarray(v).tolist() for k, v in stats.items()}

    def _standardize(self, road, conn):
        valid_r, valid_c = self._valid(road, conn)
        for key, data, valid, cols in [('road', road, valid_r, self.road_columns),
                                        ('connection', conn, valid_c, self.connection_columns)]:
            mean, std = np.asarray(self.normalization[key], np.float32)
            data[:, cols] = np.where(valid[:, cols], (data[:, cols] - mean) / std, 0.)
