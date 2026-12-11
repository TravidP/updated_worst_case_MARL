import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.core import digest, file_hash
from experiments.storage import atomic_json, atomic_gzip_json
from experiments.validation import validation_manifest, load_manifest, seed
from experiments.wce_holdout import run_holdout


class WCEHoldoutTests(unittest.TestCase):
    def test_density_manifest_roundtrip(self):
        for network, rate in [('grid',5000.), ('monaco',3972.2221666666665)]:
            with tempfile.TemporaryDirectory() as work:
                path=Path(work)/'validation.json'
                manifest=validation_manifest(network,41001,True,rate)
                atomic_json(path,manifest)
                self.assertEqual(load_manifest(path,network,True)[1],digest(manifest))
                manifest['demand_veh_h']=3000
                atomic_json(path,manifest)
                with self.assertRaisesRegex(ValueError,'profile identity'):
                    load_manifest(path,network,True)
                for invalid in (None, '5000', True, 0, -1):
                    manifest['demand_veh_h'] = invalid
                    atomic_json(path,manifest)
                    with self.assertRaisesRegex(ValueError,'positive finite number'):
                        load_manifest(path,network,True)

    def test_paired_arms_resume_and_reject_wrong_parent(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            run=root/'wce'
            out=root/'holdout'
            run.mkdir()
            parent=root/'selected-controller'
            cp_ref=dict(name=parent.name,hash='controllerhash')
            config=run/'controller.ini'
            config.write_text('fixture')
            atomic_json(run/'manifest.json',dict(stage='wce',source='frozen',parents={'controller':cp_ref},
                parallel={'demand_veh_h':5000.},pilot=False,network='grid',controller='ppo',seed=101,
                config_hash=file_hash(config)))
            atomic_json(run/'result.json',dict(status='max_budget_reached',best='b',final_checkpoint='f'))
            atomic_json(run/'references.json',dict(roles=dict(best='b',final='f',best_inference='bi',final_inference='fi')))
            def inspect(path):
                if Path(path)==parent:return dict(kind='full',hash=cp_ref['hash'])
                return dict(kind='inference',hash=Path(path).name,parents={'controller':cp_ref},
                            signatures={'wce':{'architecture_version':3}})
            visits=[]
            def fake_evaluation(request):
                self.assertIs(request['tripinfo'],True)
                ids=request['indices']
                arm=Path(request['rows_directory']).name
                limited=not visits
                visits.append((arm,list(ids)))
                for i in ids[:4] if limited else ids:
                    ns=request['manifest_hash']
                    row=dict(scenario='wce',realization=i,generator=request['generator'],sumo_seed=seed(ns,'wce',i,'sumo'),
                             arrival_seed=seed(ns,i,'traffic'),policy_seed=seed(ns,'wce',i,'policy'),
                             generator_seed=seed(ns,i,'wce'),mean_queue=i+len(arm),
                             horizon=6600,sample_count=6600,demand_hash=f'{arm}-{i}',
                             scheduled=75,inserted=70,completed=42,arrived=44,removed=2,pending=5,remaining=26)
                    atomic_gzip_json(Path(request['rows_directory'])/f'wce_{i:02}.json.gz',
                                     dict(identity=request['row_identity'],hash=digest(row),row=row))
                return dict(interrupted=limited)
            with patch('experiments.wce_holdout.inspect_checkpoint',side_effect=inspect), \
                    patch('experiments.wce_holdout.evaluate',side_effect=fake_evaluation):
                first=run_holdout(run,parent,out)
                self.assertEqual(first['status'],'interrupted')
                self.assertEqual(first['rollouts'],24)
                second=run_holdout(run,parent,out)
                self.assertEqual(second['status'],'complete')
                self.assertEqual(second['rollouts'],30)
                self.assertEqual(second['vehicle_counts']['best']['means']['completed'],42)
                self.assertEqual(second['vehicle_counts']['best']['totals']['completed'],420)
                self.assertEqual(second['vehicle_counts']['best']['completion_rate'],.6)
                self.assertEqual(visits[-1],('best',list(range(4,10))))
                self.assertEqual(second['paired']['best_minus_final']['mean_queue_difference'],-1)
                self.assertEqual(second,run_holdout(run,parent,out))
                self.assertEqual(len(visits),4)
                with self.assertRaisesRegex(ValueError,'parent'):
                    run_holdout(run,root/'different',out)


if __name__=='__main__':unittest.main()
