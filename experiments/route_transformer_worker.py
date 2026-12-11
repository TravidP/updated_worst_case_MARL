"""Train an OD route Transformer against an immutable signal controller in SUMO."""
import argparse
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import time
import uuid
import zlib

from experiments.runtime import configure_threads
configure_threads(1, 1)
from experiments.checkpoint import Checkpoints, inspect_checkpoint, load_checkpoint
from experiments.core import ROOT, digest, file_hash
from experiments.route_transformer_rollout import (
    BLOCK, WINDOW, PER_BLOCK, NOMINAL, budget, calibrate, choices, count_limits, parameter_hash,
    rollout, rollout_seed, next_window_fingerprint,
)
from experiments.storage import append_record, atomic_gzip_json, atomic_json, read_gzip_json

STREAMS = ('blocks.jsonl.gz', 'episodes.jsonl.gz', 'validation.jsonl.gz')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--network', required=True, choices=['grid', 'monaco'])
    p.add_argument('--controller', required=True, choices=['ppo', 'ma2c'])
    p.add_argument('--parent', required=True, type=Path)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--episodes', type=int, default=30000)
    p.add_argument('--horizon', type=int, default=6600, help='Complete 600-second budget blocks')
    p.add_argument('--demand-veh-h', type=float)
    p.add_argument('--validate-every', type=int, default=100)
    p.add_argument('--checkpoint-every', type=int, default=10)
    p.add_argument('--validation-seeds', default='51001,51002,51003')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, help='Checkpoint and exit at this completed episode')
    p.add_argument('--audit', action='store_true', help='Also retain expanded per-vehicle requests')
    args = p.parse_args(argv)
    args.validation_seeds = [int(x) for x in args.validation_seeds.split(',')]
    args.demand_veh_h = NOMINAL[args.network] if args.demand_veh_h is None else args.demand_veh_h
    if (args.horizon < BLOCK or args.horizon % BLOCK or
            min(args.episodes, args.checkpoint_every, args.validate_every) < 1 or
            (args.stop_after is not None and not 1 <= args.stop_after <= args.episodes) or
            not math.isfinite(args.demand_veh_h) or args.demand_veh_h <= 0):
        p.error('Positive horizons, episode targets, flow and intervals are required; horizon must be a multiple of 600.')
    if (len(set(args.validation_seeds)) != len(args.validation_seeds) or
            not all(0 <= s < 2**31 for s in [args.seed, *args.validation_seeds])):
        p.error('Validation seeds must be distinct and all seeds must be uint31.')
    limits = count_limits(args.demand_veh_h)
    for k in range(args.horizon // BLOCK):
        if budget(args.demand_veh_h, k) < 1:
            p.error('Demand must give a positive budget in every block.')
        choices(budget(args.demand_veh_h, k), PER_BLOCK, limits)
    return args


def read_json(path):
    return json.loads(path.read_text())


def check_parent(args):
    checkpoint = inspect_checkpoint(args.parent)
    sig = checkpoint['signatures'].get('controller', {})
    if checkpoint['kind'] != 'full' or (sig.get('network'), sig.get('family')) != (args.network, args.controller):
        raise ValueError('Frozen parent must be a full checkpoint for this map/controller')
    parent_manifest = read_json(args.parent.resolve().parent.parent/'manifest.json')
    if parent_manifest.get('config_hash') and parent_manifest['config_hash'] != file_hash(args.config):
        raise ValueError('Frozen parent configuration checksum mismatch')
    return dict(name=args.parent.name, hash=checkpoint['hash'])


def manifest(args, parent):
    paths = ['agents/route_transformer.py', 'envs/route_observation.py', 'envs/experiment_env.py',
             'experiments/route_transformer_rollout.py', 'experiments/route_transformer_worker.py']
    return dict(schema='od_route_transformer_v1', stage='wce', method='route_transformer',
                network=args.network, controller=args.controller, seed=args.seed, parents={'controller':parent},
                config_hash=file_hash(args.config), source={p:file_hash(ROOT/p) for p in paths},
                parallel={'demand_veh_h':args.demand_veh_h, 'episode_offset':0},
                protocol=dict(training_seconds=args.horizon, validation_seconds=args.horizon,
                              demand_seconds=WINDOW, budget_block_seconds=BLOCK, control_seconds=5,
                              target_episodes=args.episodes, checkpoint_every=args.checkpoint_every,
                              validation_every=args.validate_every, wce_validation_repeats=len(args.validation_seeds),
                              validation_seeds=args.validation_seeds, normalization_seed=81001,
                              normalization_seconds=args.horizon, count_limits=list(count_limits(args.demand_veh_h)),
                              block_budgets=[budget(args.demand_veh_h, k) for k in range(args.horizon//BLOCK)],
                              reward_divisor=3000 if args.network=='grid' else 1000, gamma=1))


def repair_tail(path, offset):
    """Only a torn final gzip member may be discarded, retaining committed attempt history."""
    if not path.exists():
        if offset:
            raise ValueError(f'Missing committed log: {path}')
        return
    if path.stat().st_size < offset:
        raise ValueError(f'Truncated committed log: {path}')
    with path.open('r+b') as handle:
        handle.seek(offset)
        chunk = b''
        decoder = None
        while True:
            if not chunk:
                chunk = handle.read(65536)
                if not chunk:
                    break
            if decoder is None:
                decoder = zlib.decompressobj(31)
            decoder.decompress(chunk)
            chunk = decoder.unused_data
            if decoder.eof:
                offset = handle.tell() - len(chunk)
                decoder = None
        if decoder is not None:
            handle.truncate(offset)


def frozen_files(run, sensor, identity):
    route_rows = [dict(origin=o, destination=d, edges=list(edges))
                  for (o, d), edges in zip(sensor.topology.pairs, sensor.topology.routes)]
    routing = dict(network=identity['network'], routes=route_rows)
    path = run/'routes.json.gz'
    if path.exists():
        if read_gzip_json(path) != routing:
            raise ValueError('Reachability or cached routes changed')
    else:
        atomic_gzip_json(path, routing)
    return digest(routing)


def run(args, stopped):
    from agents.controller import Controller
    from agents.route_transformer import RouteTransformer
    from envs.experiment_env import make_environment
    from envs.route_observation import RouteObservation
    run_dir = args.output.resolve()
    parent = check_parent(args)
    identity = manifest(args, parent)
    mf = run_dir/'manifest.json'
    if mf.exists():
        if not args.resume:
            raise ValueError('Run already exists. Use --resume to restore it.')
        if read_json(mf) != identity:
            raise ValueError('Run, parent, implementation or protocol differs from original manifest')
    else:
        if args.resume:
            raise ValueError('Cannot resume a run without its manifest')
        atomic_json(mf, identity)
    store = Checkpoints(run_dir)
    latest = store.role('latest')
    if latest and (run_dir/'result.json').exists():
        prior = read_json(run_dir/'result.json')
        if prior.get('status') == 'max_budget_reached':
            final = store.role('final')
            if final != latest or not final or final.name != prior.get('final_checkpoint'):
                raise ValueError('Terminal checkpoint and run result disagree')
            inspect_checkpoint(final)
            return prior

    windows = args.horizon // WINDOW
    attempt = uuid.uuid4().hex
    with contextlib.ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix='route-wce-'))
        env = make_environment(args.network, args.controller, tmp, args.seed, config_path=args.config,
                               demand_veh_h=args.demand_veh_h)
        stack.callback(env.terminate)
        env.reset_episode(1, evaluation=True, horizon=args.horizon)
        ctrl = Controller(env, args.controller, args.seed, training=False)
        stack.callback(ctrl.close)
        load_checkpoint(args.parent, {'controller':ctrl}, inference=True)
        frozen_hash = parameter_hash(ctrl)
        sensor = RouteObservation(env)
        route_hash = frozen_files(run_dir, sensor, identity)
        model = RouteTransformer(sensor.topology, args.network, args.seed,
                                 count_range=count_limits(args.demand_veh_h))
        stack.callback(model.close)
        model_map = {'wce':model}
        norm_path = run_dir/'normalization.json'
        if norm_path.exists():
            norm = read_json(norm_path)
            if norm['route_hash'] != route_hash or norm['parent_hash'] != parent['hash']:
                raise ValueError('Feature scale provenance mismatch')
            sensor.set_normalization(norm['statistics'])
        else:
            if latest:
                raise ValueError('Missing fixed nominal feature scales')
            atomic_json(run_dir/'progress.json', dict(phase='calibration', episode=0, updated=time.time()))
            scales = calibrate(env, ctrl, sensor, args.horizon)
            norm = dict(route_hash=route_hash, parent_hash=parent['hash'], nominal_seed=81001,
                        horizon=args.horizon, statistics=scales)
            atomic_json(norm_path, norm)
        run_hash = digest([identity, route_hash, norm, frozen_hash])
        episode, best_score, best_episode, best_name = 0, None, None, None
        if latest:
            state = load_checkpoint(latest, model_map)
            if state['run_hash'] != run_hash:
                raise ValueError('Recovery point belongs to different frozen inputs')
            episode = state['episode']
            best_score, best_episode, best_name = (state[k] for k in ('best_score','best_episode','best_full'))
        else:
            state = {}
        for stream in STREAMS:
            repair_tail(run_dir/stream, state.get('log_offsets', {}).get(stream, 0))
        append_record(run_dir/'attempts.jsonl', dict(attempt=attempt, resume_episode=episode, wall_time=time.time()))
        def counters(completed, block=0):
            return dict(wce_updates=completed, wce_macro_steps=completed*windows+block,
                        stage_steps=(completed*windows+block)*(WINDOW//5))
        def progress(phase, **more):
            atomic_json(run_dir/'progress.json', dict(phase=phase, episode=episode, target_episodes=args.episodes,
                        best_score=best_score, best_episode=best_episode, updated=time.time(), **counters(episode), **more))
        def checkpoint(improved=False):
            nonlocal best_name
            if parameter_hash(ctrl) != frozen_hash:
                raise ValueError('Frozen signal-controller parameters changed')
            name = f'e{episode:06d}_route_{attempt[:8]}'
            if improved:
                best_name = name
            offsets = {s:(run_dir/s).stat().st_size if (run_dir/s).exists() else 0 for s in STREAMS}
            state = dict(episode=episode, best_score=best_score, best_episode=best_episode, best_full=best_name,
                         log_offsets=offsets, run_hash=run_hash)
            store.publish(name, model_map, state, parents=identity['parents'])
            # All roles move together once the complete model, RMSProp slots and runner state are durable.
            refs = store.read()
            refs['latest'] = (refs['latest']+[name])[-2:]
            roles = refs['roles']
            roles['latest'] = name
            if best_name:
                roles['best'] = best_name
            if episode == 15000:
                roles['15k'] = name
                roles['15k_best'] = best_name
            if episode == args.episodes:
                roles['final'] = name
            atomic_json(store.index, refs)
            store.collect()
            return name
        def validate():
            nonlocal best_episode, best_score
            progress('validating', validation_episode=episode)
            validation = []
            for val_seed in args.validation_seeds:
                record = rollout(env, ctrl, sensor, model, rollout_seed(args.network, 'validation', val_seed),
                                 args.horizon, args.demand_veh_h)
                validation.append(dict(record, seed=val_seed))
            score = sum(r['mean_queue'] for r in validation) / len(validation)
            improved = best_score is None or score > best_score
            if improved:
                best_score, best_episode = score, episode
            append_record(run_dir/'validation.jsonl.gz', dict(episode=episode, attempt=attempt,
                          wall_time=time.time(), score=score, rollouts=validation, learner=counters(episode)))
            return improved
        if not latest:
            checkpoint(improved=validate())
        while episode < args.episodes and not stopped() and (args.stop_after is None or episode < args.stop_after):
            train_episode = episode + 1
            base = rollout_seed(args.network, 'train', args.seed, train_episode)
            started = time.monotonic()
            live = []
            def record_window(row, vehicles):
                row.update(episode=train_episode, attempt=attempt, wall_time=time.time(),
                           learner=counters(episode, row['block']+1))
                if args.audit:
                    row['vehicles'] = vehicles
                append_record(run_dir/'blocks.jsonl.gz', row)
                live.append(dict(end_seconds=row['end_seconds'], mean_queue=row['mean_queue']))
                progress('training', live_episode=train_episode, block_queues=live)
            progress('training', live_episode=train_episode, block_queues=[])
            summary = rollout(env, ctrl, sensor, model, base, args.horizon, args.demand_veh_h,
                              learn=True, on_window=record_window)
            episode = train_episode
            summary.update(episode=episode, cumulative_episode=episode, attempt=attempt,
                           elapsed_seconds=time.monotonic()-started, wall_time=time.time(), learner=counters(episode),
                           stage_steps=counters(episode)['stage_steps'])
            append_record(run_dir/'episodes.jsonl.gz', summary)
            improved = False
            if episode % args.validate_every == 0 or episode == args.episodes or episode == 15000:
                improved = validate()
            if (improved or episode % args.checkpoint_every == 0 or episode == 15000 or
                    episode == args.episodes or stopped() or episode == args.stop_after):
                latest = store.path / checkpoint(improved)
            progress('training')
        # A signal can arrive between writing progress and the loop condition.
        latest = store.role('latest')
        if not latest or int(latest.name.split('_')[0][1:]) != episode:
            latest = store.path / checkpoint()
        finished = episode == args.episodes
        status = 'max_budget_reached' if finished else 'interrupted'
        restart_test = None
        if args.episodes == 1 and finished:
            from tf_compat import tf
            next_seed = rollout_seed(args.network, 'train', args.seed, episode+1)
            def fingerprint():
                return next_window_fingerprint(env, ctrl, sensor, model, next_seed, args.horizon, args.demand_veh_h)
            expected = fingerprint()
            weights_before = parameter_hash(model, all_variables=True)
            with model.graph.as_default():
                model.sess.run(tf.global_variables_initializer())
            load_checkpoint(latest, model_map)
            sensor.set_normalization(read_json(norm_path)['statistics'])
            weights_after = parameter_hash(model, all_variables=True)
            actual = fingerprint()
            if actual != expected or weights_before != weights_after:
                raise ValueError('Checkpoint reload did not reproduce optimizer state, next action and manifest')
            restart_test = dict(verified=True, optimizer_and_weights_hash=weights_after, **actual)
        progress(status)
        result = dict(status=status, restart_test=restart_test, episode=episode, completed_episodes=episode, wce_updates=episode,
                      windows_per_episode=windows, best=best_name, best_episode=best_episode, best_score=best_score,
                      latest=latest.name, final_checkpoint=latest.name if finished else None,
                      parent_parameter_hash=frozen_hash, parent_unchanged=parameter_hash(ctrl)==frozen_hash,
                      budget_conserved=True, route_hash=route_hash, run_hash=run_hash)
        atomic_json(run_dir/'result.json', result)
        return result


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop = []
        def stop_after_episode(sig, frame):
            stop.append(sig)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(sig, stop_after_episode)
        print(json.dumps(run(args, lambda:bool(stop)), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
