"""One causal SUMO rollout shared by route-Transformer training and validation."""
import hashlib
import math
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

from experiments.core import digest
from experiments.demand import materialize, mixture
from experiments.validation import seed

WINDOW = 120
BLOCK = 600
PER_BLOCK = BLOCK // WINDOW
NOMINAL = {'grid': 3000., 'monaco': 2383.3333}


def budget(flow, block):
    """Difference of rounded cumulative expectations prevents per-block rounding drift."""
    per_block = Decimal(str(flow)) / 6
    def cumulative(i):
        return int((per_block * i).to_integral_value(rounding=ROUND_HALF_UP))
    return cumulative(block + 1) - cumulative(block)


def count_limits(flow):
    expected = flow * WINDOW / 3600.
    return math.ceil(.7 * expected - 1e-10), math.floor(1.3 * expected + 1e-10)


def choices(remaining, windows, limits):
    low, high = limits
    first = max(low, remaining - (windows-1) * high)
    last = min(high, remaining - (windows-1) * low)
    if first > last:
        raise ValueError(f'No feasible count: {remaining} vehicles, {windows} windows, bounds {limits}')
    return list(range(first, last+1))


def vehicles_for_window(topology, od_indices, start, seeds):
    """Stratify the global departure slots, then independently assign slots to vehicles."""
    n = len(od_indices)
    if not n:
        return []
    times = start + (np.arange(n) + np.random.RandomState(seeds['times']).random_sample(n)) * WINDOW / n
    order = np.random.RandomState(seeds['permutation']).permutation(n)
    speed_rng = np.random.RandomState(seeds['speeds'])
    vehicles = []
    for i, index in enumerate(od_indices):
        speed = float(speed_rng.normal(1., .1))
        while speed <= 0:
            speed = float(speed_rng.normal(1., .1))
        origin, dest = topology.pairs[index]
        vehicles.append(dict(id=f'w{start // WINDOW}_{i}', origin=origin, destination=dest,
                             edges=topology.routes[index], speed_factor=speed,
                             depart=float(times[order[i]])))
    return sorted(vehicles, key=lambda row: (row['depart'],row['id']))


def rollout_seed(network, split, identifier, episode=None):
    """Validation and nominal calibration stay paired across training attempts and seeds."""
    parts = ['route-transformer-v1', network, split, int(identifier)]
    if episode is not None:
        parts.append(int(episode))
    return seed(*parts)


def advance(env, ctrl, sensor, obs):
    for _ in range(WINDOW // 5):
        actions, _, probabilities = ctrl.act(obs, env, False)
        sensor.record_policy(probabilities)
        obs, _, ctrl.previous_done = env.step(actions)
    return obs


def reset(env, ctrl, base_seed, horizon):
    obs = env.reset_episode(seed(base_seed, 'sumo'), evaluation=True, horizon=horizon)
    ctrl.reset()
    ctrl.rng.rng['policy'] = np.random.RandomState(seed(base_seed, 'signal-policy'))
    return obs


def calibrate(env, ctrl, sensor, horizon):
    """Fit feature scales only on a reproducible nominal mixture, outside the learner trajectories."""
    root_seed = rollout_seed(env.network, 'nominal', 81001)
    obs = reset(env, ctrl, root_seed, horizon)
    rates = mixture(env.groups, np.ones(11) / 11)
    rng = np.random.RandomState(seed(root_seed, 'demand'))
    samples = []
    for start in range(0, horizon, WINDOW):
        if start % BLOCK == 0:
            env.inject(materialize(rates, start, BLOCK, rng, env.resolve_route, f'cal{start}'))
        samples.append(sensor.snapshot([1., 1., (horizon - start)/horizon]))
        obs = advance(env, ctrl, sensor, obs)
    sensor.fit_normalization(samples)
    return sensor.normalization


def rollout(env, ctrl, sensor, model, base_seed, horizon, flow, *, learn=False, on_window=None):
    obs = reset(env, ctrl, base_seed, horizon)
    bounds = count_limits(flow)
    scale = 3000. if env.network == 'grid' else 1000.
    trajectory, hashes = [], []
    block_counts = []
    for k in range(horizon // WINDOW):
        start = k * WINDOW
        slot = k % PER_BLOCK
        if slot == 0:
            block_budget = budget(flow, k // PER_BLOCK)
            remaining = block_budget
            block_count = 0
        windows = PER_BLOCK - slot
        feasible = choices(remaining, windows, bounds)
        state = sensor.snapshot([remaining/block_budget, windows/PER_BLOCK, (horizon-start)/horizon])
        policy_time = sensor.decision_time
        if policy_time is not None and not 0 <= policy_time < start:
            raise ValueError(f'Noncausal signal timestamp {policy_time} at window {start}')
        streams = {s: seed(base_seed, k, s) for s in ('actions', 'times', 'permutation', 'speeds')}
        n, indices, value = model.act(state, feasible, np.random.RandomState(streams['actions']))
        n, indices = int(n), np.asarray(indices, dtype=np.int32)
        if n not in feasible or indices.shape != (n,) or (indices < 0).any() or (indices >= len(sensor.topology.pairs)).any():
            raise ValueError('Invalid count or OD action')
        vehicles = vehicles_for_window(sensor.topology, indices, start, streams)
        # Ordered choices + time, permutation and speed seeds reconstruct every request.
        manifest_hash = digest(vehicles)
        hashes.append(manifest_hash)
        env.inject(vehicles)
        queue_before = env.metrics.total
        entering_before = env.metrics.totals['inserted']
        obs = advance(env, ctrl, sensor, obs)
        if env.cur_sec != start + WINDOW:
            raise ValueError('SUMO did not complete the entire demand window')
        raw = float((env.metrics.total - queue_before) / WINDOW)
        if learn:
            trajectory.append((state, feasible, n, indices, value, raw))
        remaining -= n
        block_count += n
        if windows == 1:
            if remaining or block_count != block_budget:
                raise ValueError('The 600-second demand budget was not exhausted')
            block_counts.append(block_count)
        if on_window:
            info = model.last_action_info
            chosen_logp = np.asarray(info['od_logp'], dtype=np.float64)
            if chosen_logp.shape != (n,) or not np.isfinite(chosen_logp).all():
                raise ValueError('Invalid vehicle log probability')
            row = dict(block=k, window_in_block=slot, start_seconds=start, end_seconds=env.cur_sec,
                       budget=block_budget, remaining=remaining, feasible_counts=feasible,
                       scheduled=n, inserted=env.metrics.totals['inserted']-entering_before,
                       mean_queue=raw, source_policy_seconds=policy_time, traffic_hash=manifest_hash,
                       seeds=streams, od_indices=indices.tolist(), od_logp=chosen_logp.tolist(),
                       count_logp=float(info['count_logp']), count_entropy=float(info['count_entropy']),
                       od_entropy=float(info['od_entropy']), predicted_value=float(value),
                       rewards={'wce': dict(raw=raw, learner=raw/scale, samples=1)})
            on_window(row, vehicles)
    if sum(block_counts) != env.scheduled:
        raise ValueError('Planned vehicles and SUMO requests disagree')
    summary = env.metrics.summary(horizon)
    summary.update(scheduled=env.scheduled, block_budgets=block_counts,
                   traffic_hash=digest(hashes), rollout_seed=base_seed,
                   rewards={'wce': dict(raw=summary['mean_queue'], learner=summary['mean_queue']/scale,
                                        samples=horizon//WINDOW)})
    if learn:
        metrics = {k:float(v) for k,v in model.update(trajectory).items()}
        if not metrics or not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError('Nonfinite route-Transformer update')
        summary['diagnostics'] = {k:dict(mean=v, maximum=v) for k,v in metrics.items()}
    return summary


def next_window_fingerprint(env, ctrl, sensor, model, base_seed, horizon, flow):
    """Repeat the actual first decision and demand request from an independently reset simulator."""
    reset(env, ctrl, base_seed, horizon)
    state = sensor.snapshot([1., 1., 1.])
    if sensor.decision_time is not None:
        raise ValueError('Cold-start policy fields retained a previous signal decision')
    feasible = choices(budget(flow, 0), PER_BLOCK, count_limits(flow))
    streams = {s:seed(base_seed, 0, s) for s in ('actions', 'times', 'permutation', 'speeds')}
    n, indices, value = model.act(state, feasible, np.random.RandomState(streams['actions']))
    info = model.last_action_info
    vehicles = vehicles_for_window(sensor.topology, indices, 0, streams)
    return dict(action_hash=digest([int(n), list(map(int, indices)), float(value), float(info['count_logp']),
                                    list(map(float, info['od_logp']))]),
                traffic_hash=digest(vehicles), scheduled=len(vehicles), rollout_seed=base_seed)


def parameter_hash(ctrl, all_variables=False):
    result = hashlib.sha256()
    variables = ctrl.variables if all_variables else ctrl.trainable
    for variable, array in zip(variables, ctrl.sess.run(variables)):
        result.update(variable.name.encode())
        result.update(np.asarray(array).tobytes())
    return result.hexdigest()
