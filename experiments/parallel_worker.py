"""One isolated SUMO worker for the 15,000-episode baseline campaign."""
import argparse
import configparser
import fcntl
import json
import os
import time
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from experiments.runtime import configure_threads
from experiments.storage import atomic_json, atomic_gzip_json, read_gzip_json


def configure_model(task, config_path, output, smoke):
    """Write a reproducible INI for both training and frozen validation workers."""
    from experiments.configuration import load_controller_config
    parser = configparser.ConfigParser()
    if not parser.read(config_path):
        raise ValueError(f'Missing selected configuration {config_path}')
    alg = task['algorithm']
    if alg in ('dqn', 'ddqn'):
        family = 'dql'
        architecture, width, lstm = {
            'fc128_lstm64': ('fc_lstm', 128, 64),
            'fc64_lstm32': ('fc_lstm', 64, 32),
            'fc64_fc64': ('fc_fc', 64, 32),
            'fc128_fc64': ('fc_fc', 128, 32),
            'fc32_fc32': ('fc_fc', 32, 32),
            'fc64_fc64_lstm32': ('fc_fc_lstm', 64, 32),
        }[task['model']]
        model = parser['MODEL_CONFIG']
        values = dict(double_q=str(alg == 'ddqn').lower(), q_architecture=architecture,
                      num_fw=width, num_lstm=lstm, sequence_length=task['frames'],
                      lr_init=task['lr'], buffer_size=task['capacity'], learning_starts=5000,
                      update_interval=task['interval'], updates_per_trigger=task['batches'],
                      batch_size=64, target_interval=1000, epsilon_init=1,
                      epsilon_min=.01, epsilon_decay='linear', epsilon_decay_steps=500000,
                      reward_norm=3000 if task['map'] == 'grid' else 1000)
        if task['model'] == 'fc128_fc64':
            values['num_fw2'] = 64
        if smoke:
            values.update(learning_starts=2, batch_size=2, update_interval=2,
                          updates_per_trigger=min(2, values['updates_per_trigger']), target_interval=4,
                          buffer_size=min(64, values['buffer_size']))
        model.update({k: str(v) for k,v in values.items()})
    else:
        family = alg
    if task.get('reward_mode') == 'ma2c_neighborhood':
        parser['ENV_CONFIG'].update(reward_mode='ma2c_neighborhood', coop_gamma='0.9')
        parser['MODEL_CONFIG'].update(reward_norm='2000' if task['map'] == 'grid' else '200',
                                      reward_clip='2')
        if family == 'dql':
            parser['MODEL_CONFIG'].update(continuation_epsilon_init='0.1',
                                          continuation_epsilon_decay_steps='132000')
    # Compare before replacing on resume so an incompatible request cannot damage the run.
    import io
    buf = io.StringIO()
    parser.write(buf)
    if output.exists():
        if output.read_text() != buf.getvalue():
            raise ValueError('Run configuration changed')
    else:
        temp = output.with_suffix('.tmp')
        temp.write_text(buf.getvalue())
        temp.replace(output)
    load_controller_config(task['map'], family, output, task['seed'])
    return family


def baseline_history(checkpoint, network, family, seed, validation_hash):
    """Verify both completed stages and the exact parent weights used by continuation."""
    from experiments.checkpoint import inspect_checkpoint
    checkpoint = Path(checkpoint)
    continuation = checkpoint.parent.parent
    parent = continuation.parent/'parent'
    if continuation.name != 'baseline':
        raise ValueError('Expected the baseline continuation final')
    stages = []
    for folder, stage in ((parent, 'parent'), (continuation, 'continue')):
        identity = json.loads((folder/'manifest.json').read_text())
        result = json.loads((folder/'result.json').read_text())
        roles = json.loads((folder/'references.json').read_text())['roles']
        expected = (network, family, seed, stage, 'baseline', False, validation_hash)
        actual = tuple(identity[k] for k in ('network','controller','seed','stage','method','pilot','validation_hash'))
        if (actual != expected or result['status'] != 'max_budget_reached' or
                result['completed_episodes'] != 5000 or roles['final'] != result['final_checkpoint']):
            raise ValueError(f'Incomplete or mismatched historical baseline: {folder}')
        if stage == 'parent':
            best_name = roles['best']
            if best_name != result['best']:
                raise ValueError('Historical parent best role mismatch')
            ancestor = dict(name=best_name, hash=inspect_checkpoint(folder/'checkpoints'/best_name)['hash'])
        else:
            final = inspect_checkpoint(checkpoint)
            if (checkpoint.name != roles['final'] or final['kind'] != 'full' or
                    final['parents'] != {'controller':ancestor} or identity['parents'] != final['parents']):
                raise ValueError('Baseline continuation final or ancestor hash mismatch')
        stages.append(dict(stage=stage, episodes=result['completed_episodes'], final=roles['final']))
    return dict(stages=stages, continuation_parent=ancestor)


def dqn_parent_history(task, config, validation_hash, protocol, smoke):
    """Prove that a C branch resumes the exact same baseline trajectory up to its final."""
    from experiments.checkpoint import inspect_checkpoint
    from experiments.core import file_hash
    from experiments.runner import fingerprint
    from experiments.runtime import identity as runtime_identity

    cp = Path(task['parent']).resolve()
    origin = cp.parent.parent
    meta = json.loads((origin/'manifest.json').read_text())
    refs = json.loads((origin/'references.json').read_text())['roles']
    result = json.loads((origin/'result.json').read_text())
    prior = meta.get('parallel', {})
    expected = (task['map'], 'dql', task['seed'], 'parent', 'baseline', smoke, validation_hash)
    observed = tuple(meta[k] for k in ('network','controller','seed','stage','method','pilot','validation_hash'))
    config_hash = file_hash(config)
    if (observed != expected or prior.get('kind') not in ('screen','formal')
            or not task.get('parent_task_id') or prior.get('task_id') != task['parent_task_id']
            or prior.get('demand_veh_h') != task['flow']
            or meta.get('source') != fingerprint() or meta.get('runtime') != runtime_identity()
            or meta.get('config_hash') != config_hash or file_hash(origin/'controller.ini') != config_hash):
        raise ValueError('DQN parent configuration, source or training identity mismatch')
    if ({k:v for k,v in meta['protocol'].items() if k != 'max_episodes'} !=
            {k:v for k,v in protocol.items() if k != 'max_episodes'}):
        raise ValueError('DQN parent protocol mismatch')
    episodes = result['completed_episodes']
    cumulative = prior.get('episode_offset',0) + episodes
    expected_horizon = meta['protocol']['max_episodes']['parent']
    if (cp.parent.name != 'checkpoints' or refs.get('final') != cp.name
            or result.get('final_checkpoint') != cp.name
            or result['status'] not in ('max_budget_reached','finished_by_operator')
            or (result['status'] == 'max_budget_reached' and expected_horizon != episodes)
            or type(episodes) is not int or episodes < 0 or cumulative < 1
            or result.get('cumulative_episodes') != cumulative or task.get('starting_episode') != cumulative):
        raise ValueError('DQN parent must be its completed full final at the requested cumulative episode')
    bundle = inspect_checkpoint(cp)
    if (bundle['kind'] != 'full' or 'controller' not in bundle['signatures']
            or bundle['parents'] != meta['parents']):
        raise ValueError('DQN parent checkpoint ancestry or controller mismatch')
    return dict(stages=[dict(stage=prior['kind'], episodes=episodes, cumulative_episodes=cumulative,
                             task_id=prior['task_id'], final=cp.name, hash=bundle['hash'])])


def train(request, run, source):
    from experiments import runner
    from experiments.core import digest
    from experiments.demand import profiles
    from experiments.protocol import scientific_protocol
    from experiments.validation import load_manifest

    task = request['task']
    net = task['map']
    if net not in ('grid', 'monaco') or task['kind'] not in ('screen','formal'):
        raise ValueError('Unknown campaign task')
    smoke = bool(request.get('smoke'))
    screen = task['kind'] == 'screen'
    parent = task.get('parent')
    offset = int(task.get('starting_episode', 0))
    target = request['target_episodes'] if 'target_episodes' in request else task['target_episodes']
    continuous = target is None
    if not continuous:
        target = int(target)
    if screen:
        expected = 10 if smoke else 1000
    elif continuous:
        if (task['id'] not in ('C01','C04','C07','C10') or task['seed'] != 11
                or task['algorithm'] not in ('dqn','ddqn') or not request.get('finish_file')):
            raise ValueError('Continuous training requires a Seed 11 formal DQN and a finish control')
        expected = None
    else:
        expected = 2 if smoke else 5000 if parent else 15000
    if target != expected:
        raise ValueError(f'Unexpected {task["kind"]} horizon {target}; expected {expected}')
    stage = 'parent'
    suffix = 'large' if net == 'grid' else 'real'
    family = 'dql' if task['algorithm'] in ('ddqn','dqn') else task['algorithm']
    selected = source/'selection'/f'config_{family}_{suffix}.ini'
    config = run/'controller.ini'
    configure_model(task, selected, config, smoke)
    original_validation = request.get('validation') or source/(net+'_validation.json')
    validation, orig_hash = load_manifest(original_validation,net,True)
    base_rate = 3000 if net == 'grid' else 2383.3333
    rate = float(task['flow'])
    if abs(rate-base_rate)>1e-6:
        validation = dict(validation,profiles_hash=digest(profiles(net,rate)),demand_veh_h=rate)
    history = {}
    if parent and not continuous:
        history = baseline_history(parent, net, family, task['seed'], orig_hash)
        if offset != sum(stage['episodes'] for stage in history['stages']) or abs(rate-base_rate)>1e-6:
            raise ValueError('Mismatched cumulative baseline budget or demand')
    elif offset and not parent:
        raise ValueError('Positive episode offset requires a verified baseline final')

    protocol = scientific_protocol()
    protocol['validation_repeats'] = 1 if smoke or (parent and not continuous) else 3
    protocol['validation_every'] = 100
    protocol['checkpoint_every'] = 1 if smoke else 10
    protocol['min_episodes'][stage] = 1000
    protocol['max_episodes'][stage] = target
    if smoke:
        # Ten short milestones mirror the 100..1000 production validation schedule.
        protocol.update(training_seconds=55, demand_seconds=5, validation_every=1)
    validation_hash = digest(validation)
    if continuous and parent:
        history = dqn_parent_history(task, config, validation_hash, protocol, smoke)
    options = SimpleNamespace(network=net,controller=family,seed=task['seed'],stage=stage,
                              method='baseline',parent=parent,wce=None,pilot=smoke,
                              resume=bool(request.get('resume')),config=str(config),audit=False,
                              pilot_block_seconds=5 if smoke else None,pilot_stop_after=None,segment_seconds=0)
    if continuous:
        options.finish_file = Path(request['finish_file'])
    # A worker killed before its first durable checkpoint can replay its initial state.
    # Tag the new attempt at step zero; current_series excludes abandoned old records.
    refs = run/'references.json'
    roles = json.loads(refs.read_text()).get('roles', {}) if refs.exists() else {}
    if roles.get('latest') and not options.resume:
        raise ValueError('Training output already initialized; resume explicitly')
    # The runner compares the manifest identity even if the earlier attempt died
    # before creating its first recovery point. Fresh initial state is then replayable.
    options.resume = bool(roles.get('latest'))
    spec = dict(kind=task['kind'],task_id=task['id'],episode_offset=offset,
                target_episodes=target,demand_veh_h=rate)
    if history:
        spec['baseline_history'] = history
    if continuous and parent:
        spec['parent_task_id'] = task['parent_task_id']
    return runner._run(options,run,protocol,validation,validation_hash, parallel=spec)


def evaluate_role(request, run, source):
    """One scenario shard; persist every rollout so pause/retry never repeats finished rows."""
    from experiments.checkpoint import inspect_checkpoint
    from experiments.core import digest
    from experiments.demand import profiles
    from experiments.dispatch import pause_requested
    from experiments.scenarios import definitions
    from experiments.validation import evaluate
    task = request['task']
    train_dir = Path(request.get('train_dir') or Path(request['campaign_root'])/'runs'/task['train_id'])
    meta = json.loads((train_dir/'manifest.json').read_text())
    net = meta['network']
    role = task['role']
    if role not in ('best','early_best','final'):
        raise ValueError('Unknown checkpoint role')
    ckname = json.loads((train_dir/'references.json').read_text())['roles'][role+'_inference']
    if task.get('checkpoint', ckname) != ckname:
        raise ValueError('Pinned evaluation role changed')
    cp = train_dir/'checkpoints'/ckname
    cphash = inspect_checkpoint(cp)['hash']
    suite = json.loads((source/'formal'/(net+'_test.json')).read_text())
    if (suite['network']!=net or suite['split']!='test' or not suite['frozen'] or
            suite['scenarios']!=definitions(net,'seen')+definitions(net,'test')):
        raise ValueError('Noncanonical holdout suite')
    rate = meta['parallel']['demand_veh_h']
    suite = dict(suite, profiles_hash=digest(profiles(net,rate)),demand_veh_h=rate)
    smoke = bool(request.get('smoke'))
    repeats = 1 if smoke else 10
    scene = next(x for x in suite['scenarios'] if x['id']==task['scenario'])
    identity = dict(checkpoint=cphash,train_id=task['train_id'],role=role,
                    scenario=scene['id'],manifest_hash=digest(suite),smoke=smoke)
    manifest_path=run/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=identity:
        raise ValueError('Evaluation resume identity mismatch')
    atomic_json(manifest_path,identity)
    scores=[]
    for i in range(repeats):
        shard = run/f'rollout_{i:02}.json.gz'
        if shard.exists():
            payload=read_gzip_json(shard)
            if (payload['identity']!=identity or digest(payload['row'])!=payload['hash'] or
                    payload['row']['realization']!=i or payload['row']['scenario']!=scene['id']):
                raise ValueError('Evaluation shard failed identity check')
            row=payload['row']
        else:
            if pause_requested():
                return dict(status='interrupted',rollouts=len(scores))
            atomic_json(run/'progress.json',dict(phase='evaluation',completed=len(scores),
                                                 total=repeats, updated=time.time()))
            req=dict(stage='evaluate', detailed_rewards=True, network=net,controller=meta['controller'],
                     seed=meta['seed'],checkpoint=str(cp),config=str(train_dir/'controller.ini'),
                     manifest=dict(suite,scenarios=[scene]),manifest_hash=digest(suite),indices=[i],
                     repeats=1,detail=not smoke,tripinfo=not smoke,demand_veh_h=rate)
            if smoke: req['pilot_block_seconds']=5
            row=evaluate(req)['rollouts'][0]
            atomic_gzip_json(shard,dict(row=row,identity=identity,hash=digest(row)))
        scores.append(row['mean_queue'])
        atomic_json(run/'progress.json',dict(phase='evaluation',completed=len(scores),total=repeats,
                                             mean_queue=mean(scores),updated=time.time()))
    return dict(status='complete',role=role,scenario=scene['id'],rollouts=len(scores),
                completed_episodes=len(scores),score=mean(scores),checkpoint_hash=cphash)


def work(request):
    configure_threads(1,1)
    if request.get('pause_file'):os.environ['CBWCE_PAUSE_FILE']=str(request['pause_file'])
    source=Path(request.get('source_workflow',Path.home()/'cbwce-workflows/experiment-02')).resolve()
    run=Path(request['run_dir']).resolve()
    run.mkdir(parents=True,exist_ok=True)
    with (run/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if request['task']['kind']=='evaluate':
                result=evaluate_role(request,run,source)
            else:
                result=train(request,run,source)
            atomic_json(run/'result.json',result)
            return result
        except Exception as exc:
            atomic_json(run/'worker_error.json',dict(error=repr(exc),wall_time=time.time()))
            raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True)
    args=parser.parse_args()
    work(json.loads(args.request.read_text()))
