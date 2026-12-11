"""Paired, held-out closed-loop evaluation of two frozen WCEs and random demand."""
import fcntl
import json
import math
import time
from pathlib import Path
from statistics import mean

from experiments.checkpoint import inspect_checkpoint
from experiments.core import digest, file_hash
from experiments.dispatch import pause_requested
from experiments.reporting import bootstrap_mean_ci
from experiments.storage import atomic_json, read_gzip_json
from experiments.validation import evaluate, seed


ARMS = ('best', 'final', 'domain_randomization')
N_REALIZATIONS = 10
VEHICLE_COUNTS = ('scheduled','inserted','arrived','completed','removed','pending','remaining')


def _read_arm(folder, identity, arm, namespace, horizon):
    rows = {}
    for path in sorted(folder.glob('wce_*.json.gz')):
        bundle = read_gzip_json(path)
        row = bundle['row']
        index = row['realization']
        if (type(index) != int or not 0 <= index < N_REALIZATIONS or index in rows
                or path.name != f'wce_{index:02}.json.gz' or bundle['identity'] != identity
                or bundle['hash'] != digest(row) or row['scenario'] != 'wce'
                or row['generator'] != ('domain_randomization' if arm == 'domain_randomization' else 'wce')):
            raise ValueError(f'Invalid WCE holdout row: {path}')
        streams = dict(sumo_seed=seed(namespace,'wce',index,'sumo'),
                       policy_seed=seed(namespace,'wce',index,'policy'),
                       generator_seed=seed(namespace,index,'wce'), arrival_seed=seed(namespace,index,'traffic'))
        if (row['sample_count'] != horizon or row['horizon'] != horizon
                or not math.isfinite(row['mean_queue']) or row['mean_queue'] < 0
                or any(row[k] != expected for k, expected in streams.items())):
            raise ValueError(f'Invalid WCE horizon, queue or held-out seed: {path}')
        rows[index] = row
    return rows


def _summarize(rows, namespace):
    average = {arm: mean(r['mean_queue'] for r in data.values()) for arm, data in rows.items()}
    vehicles = {}
    for arm, data in rows.items():
        totals = {key: sum(r[key] for r in data.values()) for key in VEHICLE_COUNTS}
        vehicles[arm] = dict(totals=totals, means={k:v/len(data) for k,v in totals.items()},
                             completion_rate=totals['completed']/totals['inserted'] if totals['inserted'] else None)
    comparisons = {}
    for arm, reference in (('best','domain_randomization'), ('final','domain_randomization'), ('best','final')):
        paired = []
        for i in range(N_REALIZATIONS):
            left, right = rows[arm][i], rows[reference][i]
            keys = ('sumo_seed', 'arrival_seed', 'policy_seed', 'generator_seed', 'horizon', 'sample_count')
            if any(left[k] != right[k] for k in keys):
                raise ValueError('Unpaired WCE holdout streams or horizon')
            paired.append(left['mean_queue'] - right['mean_queue'])
        comparisons[f'{arm}_minus_{reference}'] = dict(
            mean_queue_difference=mean(paired), differences=paired,
            ci95=bootstrap_mean_ci(paired,[namespace,arm,reference]),
            wins=sum(delta > 0 for delta in paired))
    return dict(mean_queue=average, vehicle_counts=vehicles, paired=comparisons)


def run_holdout(wce_run, parent_checkpoint, output, *, pilot_block_seconds=None):
    """Evaluate the completed WCE run's best/final against its original full controller parent.

    Every arm uses identical held-out random stream identities. Demand hashes may
    differ because each generator chooses its own mixtures. Durable rollout rows
    allow an interrupted job to resume with only the missing realizations.
    """
    run, parent, out = Path(wce_run), Path(parent_checkpoint), Path(output)
    meta = json.loads((run/'manifest.json').read_text())
    result = json.loads((run/'result.json').read_text())
    if meta['stage'] != 'wce' or result['status'] != 'max_budget_reached':
        raise ValueError('WCE holdout requires a completed offline WCE')
    if pilot_block_seconds is not None and (not meta['pilot'] or pilot_block_seconds < 5 or pilot_block_seconds % 5):
        raise ValueError('Only a pilot can shorten complete WCE blocks')
    parent_bundle = inspect_checkpoint(parent)
    expected_parent = dict(hash=parent_bundle['hash'], name=parent.name)
    if parent_bundle['kind'] != 'full' or meta['parents'].get('controller') != expected_parent:
        raise ValueError('Frozen controller does not match the WCE parent')
    roles = json.loads((run/'references.json').read_text())['roles']
    if roles['best'] != result['best'] or roles['final'] != result['final_checkpoint']:
        raise ValueError('WCE terminal roles differ from the completed run')
    snapshots = {role: run/'checkpoints'/roles[role+'_inference'] for role in ('best','final')}
    hashes = {}
    for role, snapshot in snapshots.items():
        bundle = inspect_checkpoint(snapshot)
        if (bundle['parents'].get('controller') != expected_parent
                or bundle['signatures']['wce'].get('architecture_version') != 3):
            raise ValueError(f'Incompatible {role} WCE')
        hashes[role] = bundle['hash']
    config = run/'controller.ini'
    if file_hash(config) != meta['config_hash']:
        raise ValueError('Frozen controller config changed')
    rate = meta['parallel']['demand_veh_h']
    # This namespace is independent of all training and validation streams.
    # Keep it identical across policies evaluated on this map and density.
    design = dict(schema='wce_closed_loop_holdout_v1', network=meta['network'],
                  demand_veh_h=rate, block_seconds=pilot_block_seconds or 600, realizations=N_REALIZATIONS)
    namespace = digest(design)
    horizon = 11 * design['block_seconds']
    identity = dict(design=design, namespace=namespace, parent=expected_parent, tripinfo=True,
                    wce_checkpoints=hashes, source=meta['source'], config_hash=meta['config_hash'])
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.holdout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = out/'holdout_manifest.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != identity:
            raise ValueError('WCE holdout identity changed on resume')
        atomic_json(manifest_path, identity)
        rows = {arm: _read_arm(out/arm,digest([identity,arm]),arm,namespace,horizon) for arm in ARMS}
        total = len(ARMS)*N_REALIZATIONS
        progress_file = out/'progress.json'
        atomic_json(progress_file,dict(phase='holdout',completed=sum(map(len,rows.values())),total=total,updated=time.time()))
        for arm in ARMS:
            folder = out/arm
            folder.mkdir(exist_ok=True)
            row_identity = digest([identity,arm])
            missing = sorted(set(range(N_REALIZATIONS)) - rows[arm].keys())
            if missing and not pause_requested():
                request = dict(stage='wce', generator='domain_randomization' if arm=='domain_randomization' else 'wce',
                               network=meta['network'], controller=meta['controller'], seed=meta['seed'],
                               checkpoint=str(snapshots[arm]) if arm in snapshots else None,
                               parent=str(parent), config=str(config), demand_veh_h=rate, tripinfo=True,
                               manifest_hash=namespace, repeats=N_REALIZATIONS, indices=missing,
                               rows_directory=str(folder), row_identity=row_identity,
                               progress_file=str(progress_file), completed_before=sum(map(len,rows.values())),
                               holdout_arm=arm, holdout_total=total)
                if pilot_block_seconds is not None:
                    request.update(pilot_block_seconds=pilot_block_seconds, pilot_horizon=11*pilot_block_seconds)
                outcome=evaluate(request)
                rows[arm] = _read_arm(folder,row_identity,arm,namespace,horizon)
                if len(rows[arm]) < N_REALIZATIONS and not outcome.get('interrupted'):
                    raise ValueError('WCE holdout worker did not publish all requested rows')
        count = sum(map(len,rows.values()))
        summary = dict(status='complete' if count == total else 'interrupted',
                       completed_episodes=count, rollouts=count, realizations=N_REALIZATIONS,
                       namespace=namespace, parent_hash=parent_bundle['hash'], wce_checkpoints=hashes)
        if summary['status']=='complete':
            summary.update(_summarize(rows,namespace))
        atomic_json(progress_file,dict(phase=summary['status'],completed=count,total=total,updated=time.time()))
        atomic_json(out/'result.json',summary)
        return summary
