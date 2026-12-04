"""Report selection, lossless history compression and consistent publication."""
import gzip
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('export_reports', ROOT / 'scripts/reports/export-training-reports.py')
reports = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reports)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='reports-test-', dir=ROOT / 'artifacts')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.run = 'artifacts/step5/example'
        self.state = dict(format='step5-recovery-league/2.2.0', iteration=60, games_done=19200,
            signature=dict(implementation='recorded-source', config=dict(learning_rate=1e-5)),
            origin=dict(bc_run='artifacts/step5/il'),
            evaluations=[dict(report=self.run + '/evaluations/monitor-0003/report.json')],
            champion_gate=dict(recent=[]))
        self.put(self.run + '/state.json', reports.encode(self.state).replace(b'\n', b'\r\n'))
        self.put(self.run + '/retention-history.json', {'iteration-0057/report.json': {'summary': {'iteration': 57}}})
        for iteration in (57, 58, 59, 60):
            self.put(f'{self.run}/iteration-{iteration:04d}/report.json',
                     dict(iteration=iteration, timings=dict(iteration_seconds=1)))

    def put(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else reports.encode(value))
        return path

    def export(self, **kwargs):
        return reports.export(self.root, self.run, **kwargs)

    def teacher_diagnostics(self):
        qualification=dict(passed=True,required_iterations=4,target=.25,beta=.16110139609854138,
            observations=[dict(generation=g,raw_shares=[1.25,1.75]) for g in range(56,60)])
        self.state['teacher_phase']=dict(weight=dict(gradient_qualification=qualification))
        self.state['search_value']=dict(stage=dict(stage='A',w=0.,scale=0.))
        self.put(self.run+'/state.json',self.state)
        history={'iteration-0057/report.json':dict(teacher_phase=dict(term=dict(fixed_beta=qualification['beta'])))}
        self.put(self.run+'/retention-history.json',history)
        source={}
        for iteration in (58,59):
            prefix=f'{self.run}/iteration-{iteration:04d}'
            self.put(prefix+'/report.json',dict(iteration=iteration,timings=dict(iteration_seconds=1),
                teacher_phase=dict(term=dict(mode='shadow',beta=1.,fixed_beta=qualification['beta'],
                    gradient_qualification=qualification)),search_value=dict(updated=False,stage=dict(stage='A',w=0.))))
            for name,value in [('collection.json',dict(tables=dict(train=28,heldout=4),
                    shadow_collection_seconds=120.3,inference=dict(positions=100))),
                    ('calibration.json',dict(estimate_ns=25_000_000,samples=[dict(root_index=0,warmup=False,elapsed_ns=200_000_000)]))]:
                path=self.put(prefix+'/teacher-shadow/'+name,reports.encode(value).replace(b'\n',b'\r\n'))
                source[path.relative_to(self.root/self.run).as_posix()]=path.read_bytes()
            self.put(prefix+'/teacher-shadow/table.json.gz',b'large teacher payload excluded')
            self.put(prefix+'/teacher-shadow/table.json.gz.receipt.json',dict(payload_only='not selected'))
        # Old/pending diagnostics and unrelated launcher logs must not even be parsed.
        for iteration in (57,60):
            for name in ('collection.json','calibration.json'):
                self.put(f'{self.run}/iteration-{iteration:04d}/teacher-shadow/{name}',b'not selected JSON')
        outside='artifacts/rust-backend/20261108T000000000000Z-shadow-training-fixture'
        self.put(outside+'/qualification.json',dict(training_command=['python','step5.py','train','--run',self.run],
            error='external launcher failure'))
        self.put(outside+'/training.log',b'not selected console output\xff')
        self.put(self.run+'/generation-0060.pt',b'checkpoint excluded')
        return source,qualification

    def test_recent_teacher_calibration_collection_and_beta_are_exported_without_external_logs(self):
        source,qualification=self.teacher_diagnostics()
        before={p:p.read_bytes() for p in (self.root/'artifacts').rglob('*') if p.is_file()}
        output,manifest=self.export(continue_export=True)
        self.assertEqual(manifest['latest_iterations'],[58,59])
        diagnostics={e['path']:e for e in manifest['files'] if '/teacher-shadow/' in e['path']}
        self.assertEqual(set(diagnostics),set(source))
        for name,raw in source.items():
            self.assertEqual((output/name).read_bytes(),raw)
            self.assertEqual(diagnostics[name]['sha256'],reports.checksum(raw))
        state=reports.load_json(output/'state.json')
        self.assertEqual(state['teacher_phase']['weight']['gradient_qualification'],qualification)
        self.assertEqual(state['search_value']['stage'],dict(stage='A',w=0.,scale=0.))
        for iteration in (58,59):
            term=reports.load_json(output/f'iteration-{iteration:04d}/report.json')['teacher_phase']['term']
            self.assertEqual(term['gradient_qualification'],qualification)
        self.assertEqual(reports.load_json(output/'retention-history.json')['iteration-0057/report.json']
            ['teacher_phase']['term']['fixed_beta'],qualification['beta'])
        self.assertFalse((output/'iteration-0057').exists());self.assertFalse((output/'iteration-0060').exists())
        self.assertFalse(any('rust-backend/' in e['source'] or e['source'].endswith('.log') for e in manifest['files']))
        self.assertFalse(any(p.suffix in ('.pt','.npz','.log') for p in output.rglob('*')))
        self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_continue_backfills_new_teacher_diagnostics_then_reuses_or_repairs_verified_bytes(self):
        source,_=self.teacher_diagnostics()
        with patch.object(reports,'REPORT_NAMES',reports.REPORT_NAMES-{'collection.json','calibration.json'}):
            old,_=self.export(output='results/old-export')
        self.assertFalse((old/'iteration-0059/teacher-shadow').exists())
        added,manifest=self.export(output='results/diagnostics-added',continue_export=True)
        self.assertEqual({e['path'] for e in manifest['files']},set(source))
        self.assertTrue(any(e['path']=='state.json' for e in manifest['reused_files']))
        _,reused=self.export(output='results/diagnostics-reused',continue_export=True)
        self.assertEqual(reused['files'],[])
        for entry in reused['reused_files']:
            if entry['path'] in source:
                self.assertEqual(entry['previous_export'],'results/diagnostics-added')
                self.assertEqual((self.root/entry['previous_export']/entry['previous_path']).read_bytes(),source[entry['path']])
        name='iteration-0059/teacher-shadow/calibration.json'
        (added/name).write_bytes(b'tampered old export')
        fixed,manifest=self.export(output='results/diagnostics-repaired',continue_export=True)
        self.assertEqual((fixed/name).read_bytes(),source[name])
        self.assertEqual({e['path'] for e in manifest['files']},{name})

    def test_cli_latest_limit_applies_to_teacher_details_with_incremental_export(self):
        self.teacher_diagnostics()
        history=reports.load_json(self.root/self.run/'retention-history.json')
        history['iteration-0058/report.json']=dict(summary=dict(iteration=58))
        self.put(self.run+'/retention-history.json',history)
        completed=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/reports/export-training-reports.py'),
            '--root',str(self.root),'--run',self.run,'--continue','--latest','1',
            '--output','results/one-detailed-iteration','--no-push'],capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stderr)
        output=self.root/'results/one-detailed-iteration';manifest=reports.load_json(output/'export-manifest.json')
        self.assertEqual(manifest['latest_iterations'],[59])
        self.assertEqual({e['path'] for e in manifest['files'] if '/teacher-shadow/' in e['path']},
            {'iteration-0059/teacher-shadow/collection.json','iteration-0059/teacher-shadow/calibration.json'})
        self.assertFalse((output/'iteration-0058').exists())

    def test_teacher_diagnostic_mutation_aborts_before_publication(self):
        self.teacher_diagnostics()
        path=self.root/self.run/'iteration-0059/teacher-shadow/calibration.json';original_encode=reports.encode
        def mutate(value):
            if value.get('format')==reports.FORMAT:path.write_bytes(b'{"estimate_ns":1}\n')
            return original_encode(value)
        with patch.object(reports,'encode',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'Report changed during export'):
                self.export(output='results/changed-teacher-diagnostic')
        self.assertFalse((self.root/'results/changed-teacher-diagnostic').exists())

    def test_domino_adoption_and_compact_evidence_are_retained(self):
        receipt=dict(contract='domino-adoption/1.0.0',generation=60,
                     checkpoint_sha256='a'*64,model_id='b'*64)
        evidence=dict(readiness='ready',assigned={'0':4,'1':3},
                      coefficients_next=[1.,.5,.5,.5,.5,.5,.5])
        self.state['domino_adoption']=receipt
        self.put(self.run+'/state.json',self.state)
        self.put(self.run+'/domino-adoption-g000060.json',receipt)
        self.put(self.run+'/iteration-0059/report.json',dict(iteration=59,diversity=evidence))
        self.put(self.run+'/retention-history.json',{'iteration-0058/report.json':{'diversity':evidence}})
        output,manifest=self.export()
        self.assertEqual(reports.load_json(output/'domino-adoption.json'),receipt)
        self.assertEqual(reports.load_json(output/'iteration-0059/report.json')['diversity'],evidence)
        self.assertEqual(reports.load_json(output/'retention-history.json')['iteration-0058/report.json']['diversity'],evidence)

    def test_fresh_start_receipt_is_exported_without_checkpoint_tensors(self):
        receipt=dict(seed_generation=1290,history_through=1330,reset=['optimizers','PPG_cache'])
        path=self.put(self.run+'/seed/manifest.json',receipt)
        self.state['signature']['config']['fresh_selfplay_seed']=dict(manifest=self.run+'/seed/manifest.json',
            sha256=reports.checksum(path.read_bytes()))
        self.put(self.run+'/state.json',self.state)
        self.put(self.run+'/seed/weights-test.pt',b'not a report')
        output,manifest=self.export()
        self.assertEqual(reports.load_json(output/'fresh-start.json'),receipt)
        self.assertFalse(list(output.rglob('*.pt')))
        path.write_bytes(b'{}')
        recovered,manifest=self.export()
        self.assertEqual((recovered/'fresh-start.json').read_bytes(),(output/'fresh-start.json').read_bytes())
        entry=next(e for e in manifest['files'] if e['path']=='fresh-start.json')
        self.assertEqual(entry['recovered_from'],'previous-report')

    def seed_provenance(self,*,rollback=False):
        seed=dict(contract='fresh-selfplay-weights/1.0.0',seed_generation=1290,history_through=1330)
        raw=reports.encode(seed);expected=reports.checksum(raw)
        ref=dict(contract='fresh-selfplay-weights/1.0.0',manifest=self.run+'/seed/manifest.json',sha256=expected)
        self.state['signature']['config']['fresh_selfplay_seed']=ref
        self.state['origin']=dict(initialization='fresh-selfplay-weights',seed_manifest_sha256=expected)
        if rollback:
            archive='a'*64;self.state['machine_transfer']=dict(archive_id=archive,origin_generation=58)
            saved=dict(self.state,iteration=62)
            backup='.training-rollback/example-g62-retained'
            original=self.put(backup+'/state.json',saved)
            record=dict(contract='step5-inplace-export-revision/1.0.0',archive_id=archive,run=self.run,
                restore_generation=58,preserved_generation=62,backup=backup,state_sha256=reports.checksum(original.read_bytes()))
            record['id']=reports.checksum(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
            self.put('.training-rollback/restore-bound.json',record)
            source=self.put(backup+'/seed/manifest.json',raw)
        else:source=self.put(self.run+'/seed/manifest.json',raw)
        self.put(self.run+'/state.json',self.state)
        return source,raw

    def test_missing_startup_seed_is_explicit_and_does_not_block_committed_report_export(self):
        source,_=self.seed_provenance();source.unlink();before=(self.root/self.run/'state.json').read_bytes()
        output,manifest=self.export(continue_export=True)
        self.assertFalse((output/'fresh-start.json').exists())
        self.assertIn(self.run+'/seed/manifest.json',{r['source'] for r in manifest['missing']})
        self.assertTrue(any('Original seed manifest is absent' in w for w in manifest['warnings']))
        self.assertEqual((self.root/self.run/'state.json').read_bytes(),before)
        self.assertFalse(source.exists());self.assertFalse(any(p.suffix in ('.pt','.npz') for p in output.rglob('*')))

    def test_seed_recovers_from_bound_rollback_backup_without_editing_training_files_and_reuses(self):
        source,raw=self.seed_provenance(rollback=True)
        self.put(source.parent/'weights.pt',b'tensors must never be exported')
        before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        output,manifest=self.export(output='results/recovered-seed',continue_export=True)
        self.assertEqual((output/'fresh-start.json').read_bytes(),raw)
        entry=next(e for e in manifest['files'] if e['path']=='fresh-start.json')
        self.assertEqual(entry['recovered_from'],'rollback-backup');self.assertEqual(entry['recorded_source'],self.run+'/seed/manifest.json')
        self.assertEqual(manifest['warnings'], [])
        self.assertFalse((self.root/self.run/'seed/manifest.json').exists())
        self.assertEqual(before,{p:p.read_bytes() for p in before})
        self.assertFalse(any(p.suffix in ('.pt','.npz') for p in output.rglob('*')))
        _,second=self.export(output='results/recovered-seed-next',continue_export=True)
        reused=next(e for e in second['reused_files'] if e['path']=='fresh-start.json')
        self.assertEqual(reused['recovered_from'],'rollback-backup')
        self.assertEqual(reused['recorded_source'],self.run+'/seed/manifest.json')
        self.assertEqual(second['warnings'], [])

    def test_seed_recovers_only_exact_bytes_from_previous_same_run_reports(self):
        source,raw=self.seed_provenance();first,_=self.export(output='results/seed-first')
        source.unlink()
        output,manifest=self.export(output='results/seed-recovered',continue_export=True)
        self.assertEqual((output/'fresh-start.json').read_bytes(),raw)
        entry=next(e for e in manifest['files'] if e['path']=='fresh-start.json')
        self.assertEqual(entry['recovered_from'],'previous-report')
        self.assertEqual(entry['recorded_source'],self.run+'/seed/manifest.json')
        self.assertEqual(manifest['warnings'], [])
        (first/'fresh-start.json').write_bytes(b'{}')
        (output/'fresh-start.json').write_bytes(b'{}')
        final,missing=self.export(output='results/seed-missing',continue_export=True)
        self.assertFalse((final/'fresh-start.json').exists())
        self.assertIn(self.run+'/seed/manifest.json',{r['source'] for r in missing['missing']})
        self.assertTrue(any('Original seed manifest is absent' in w for w in missing['warnings']))

    def test_rollback_seed_and_binding_corruption_remain_errors(self):
        source,_=self.seed_provenance(rollback=True);raw=source.read_bytes();source.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'Rollback seed manifest changed'):self.export()
        source.write_bytes(raw);state=source.parent.parent/'state.json';state.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'Rollback report state changed'):self.export()
        if (self.root/'results').exists():self.assertEqual(list((self.root/'results').glob('*')),[])

    def test_changed_rollback_provenance_during_publication_is_rejected(self):
        source,_=self.seed_provenance(rollback=True);saved=source.parent.parent/'state.json';encode=reports.encode
        def mutate(value):
            if isinstance(value,dict) and value.get('format')==reports.FORMAT:saved.write_bytes(b'{}')
            return encode(value)
        with patch.object(reports,'encode',mutate),self.assertRaisesRegex(ValueError,'Report provenance changed'):
            self.export(output='results/changed-rollback')
        self.assertFalse((self.root/'results/changed-rollback').exists())

    def test_machine_transfer_reports_are_hash_checked_and_exported_without_arrays(self):
        instruction=self.put(self.run+'/machine-transfer-resume.json',dict(reward_revision='post-transfer-reward/1.0.0'))
        original=self.put(self.run+'/machine-transfer/state-original.json',dict(iteration=58))
        self.state['machine_transfer']=dict(instruction=dict(path=instruction.relative_to(self.root).as_posix(),sha256=reports.checksum(instruction.read_bytes())),
            original_state=dict(path=original.relative_to(self.root).as_posix(),sha256=reports.checksum(original.read_bytes())))
        self.put(self.run+'/machine-transfer/weights.pt',b'excluded tensor')
        self.put(self.run+'/state.json',self.state)
        output,manifest=self.export()
        for path in (instruction,original):self.assertEqual((output/path.relative_to(self.root/self.run)).read_bytes(),path.read_bytes())
        self.assertFalse((output/'machine-transfer/weights.pt').exists())
        original.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'Machine-transfer report evidence changed'):self.export()

    def test_fresh_restart_origin_does_not_hide_upgraded_il_signature_lineage(self):
        self.seed_provenance()
        self.state['signature']['imitation_source']=dict(bc_run='artifacts/step5/upgraded-il')
        self.put(self.run+'/state.json',self.state)
        upgrade=self.put('artifacts/step5/upgraded-il/upgrade.json',dict(contract='completed-il-critic-upgrade/1.0.0',
            parent=dict(bc_run='artifacts/step5/original-il')))
        self.put('artifacts/step5/original-il/state.json',dict(signature={}))
        self.put('artifacts/step5/original-il/report.json',dict(completed=True))
        output,_=self.export()
        self.assertEqual((output/'lineage'/upgrade.relative_to(self.root)).read_bytes(),upgrade.read_bytes())
        self.assertTrue((output/'lineage/artifacts/step5/original-il/report.json').is_file())

    def test_a_branch_restart_reports_its_source_runs_seed_and_then_continues_incrementally(self):
        source='artifacts/step5/joint7-v11-2-g1290-trained-restart'
        seed_receipt=dict(seed_generation=1290,history_through=1330);seed=self.put(source+'/seed/manifest.json',seed_receipt)
        self.run='artifacts/step5/joint7-v11-2-g1290-restart-g1290';self.state['evaluations']=[]
        self.state['signature']['config']['fresh_selfplay_seed']=dict(manifest=source+'/seed/manifest.json',
            sha256=reports.checksum(seed.read_bytes()))
        self.put(self.run+'/state.json',self.state)
        marker=dict(binding=dict(contract='rust-branch-restart/1.0.0',source_run=source,destination_run=self.run),complete=True)
        self.put(self.run+'/branch-restart.json',marker)
        output,manifest=self.export(output='results/branch-first',continue_export=True)
        self.assertEqual(reports.load_json(output/'fresh-start.json'),seed_receipt)
        self.assertIn('branch-restart.json',{e['path'] for e in manifest['files']})
        self.assertEqual(manifest['reused_files'],[])
        _,second=self.export(output='results/branch-second',continue_export=True)
        self.assertIn('fresh-start.json',{e['path'] for e in second['reused_files']})

    def test_the_default_run_is_the_branch_restart(self):
        self.assertEqual(reports.DEFAULT_RUN,'artifacts/step5/joint7-v11-2-g1190-restart-3')

    def test_continue_cli_prefers_g6190_over_the_source_runs_higher_generation(self):
        restart = 'artifacts/step5/joint7-v11-2-g6190-soft8-unmasked'
        for run, generation in ((restart, 6210), (reports.G4970_RUN, 6969)):
            self.put(f'{run}/state.json', dict(self.state, iteration=generation, evaluations=[]))
            for iteration in range(generation - 2, generation + 1):
                self.put(f'{run}/iteration-{iteration:04d}/report.json', dict(iteration=iteration))

        command = [sys.executable, '-B', str(ROOT/'scripts/reports/export-training-reports.py'),
                   '--root', str(self.root), '--continue', '--no-push']
        for name, options, expected_run, generation in (
            ('restart', [], restart, 6210),
            ('explicit-source', ['--run', reports.G4970_RUN], reports.G4970_RUN, 6969),
            ('fallback', [], reports.G4970_RUN, 6969),
        ):
            if name == 'fallback':
                (self.root / restart / 'state.json').unlink()
            output = f'results/{name}'
            completed = subprocess.run([*command, '--output', output, *options], capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            bundle = self.root / output
            manifest = reports.load_json(bundle / 'export-manifest.json')
            self.assertEqual(manifest['run'], expected_run)
            self.assertEqual(manifest['committed_generation'], generation)
            self.assertEqual(manifest['latest_iterations'], [generation - 2, generation - 1])
            latest = f'iteration-{generation - 1:04d}/report.json'
            if name == 'fallback':
                reused = next(entry for entry in manifest['reused_files'] if entry['path'] == latest)
                self.assertEqual(reused['previous_export'], 'results/explicit-source')
            else:
                self.assertTrue((bundle / latest).is_file())
            self.assertFalse((bundle / f'iteration-{generation:04d}').exists())

    def test_continue_cli_exports_committed_training_across_the_g7119_restart(self):
        self.run = reports.G6190_RUN
        source = dict(run=reports.G4970_RUN, name='source-generation-006890', generation=6890)
        restart = dict(contract='restart-g7119-preparation/1.0.0', generation=7119, source=source)
        self.put(f'{reports.G4970_RUN}/state.json', dict(self.state, iteration=6969, evaluations=[]))
        self.state.update(evaluations=[], origin={}, g7119_restart=restart)
        self.state['signature']['config']['update'] = dict(grad_clip=5.9)
        for iteration in (7116, 7117, 7118, 7119, 7127, 7128, 7129):
            self.put(f'{self.run}/iteration-{iteration}/report.json',
                     dict(iteration=iteration, timings=dict(iteration_seconds=1)))
        self.put(f'{self.run}/iteration-7128/teacher-shadow/collection.json', dict(tables=dict(train=50, heldout=4)))
        self.put(f'{self.run}/retention-history.json', {})

        command = [sys.executable, '-B', str(ROOT/'scripts/reports/export-training-reports.py'),
                   '--root', str(self.root), '--continue', '--no-push']
        for generation, latest in ((7119, [7116, 7117]), (7120, [7117, 7119]), (7129, [7127, 7128])):
            with self.subTest(generation=generation):
                self.put(f'{self.run}/state.json', dict(self.state, iteration=generation))
                if generation == 7129:
                    history = {f'iteration-{i}/report.json': dict(summary=dict(iteration=i))
                               for i in range(7119, 7127)}
                    self.put(f'{self.run}/retention-history.json', history)
                output = f'results/g{generation}'
                completed = subprocess.run([*command, '--output', output], capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                bundle = self.root / output
                manifest = reports.load_json(bundle / 'export-manifest.json')
                self.assertEqual(manifest['run'], self.run)
                self.assertEqual(manifest['committed_generation'], generation)
                self.assertEqual(manifest['latest_iterations'], latest)
                self.assertEqual(manifest['training_restart'], dict(generation=7119, skipped_iteration=7118,
                                                                    source=source))
                self.assertFalse(manifest['missing'])
                entries = manifest['files'] + manifest['reused_files']
                paths = {entry['path'] for entry in entries}
                for iteration in latest:
                    self.assertIn(f'iteration-{iteration}/report.json', paths)
                self.assertNotIn('iteration-7118/report.json', paths)
                self.assertNotIn(f'iteration-{generation}/report.json', paths)
                if generation == 7129:
                    self.assertEqual(reports.load_json(bundle/'retention-history.json'), history)
                    self.assertIn('iteration-7128/teacher-shadow/collection.json', paths)
                    self.assertEqual(reports.load_json(bundle/'recorded-config.json')['update']['grad_clip'], 5.9)

    def test_both_in_place_restarts_skip_their_checkpoint_only_transitions(self):
        """g8031: a second in-place restart; its g8030 transition is skipped as well, and both are marked."""
        self.run = reports.G6190_RUN
        first = dict(contract='restart-g7119-preparation/1.0.0', generation=7119,
                     source=dict(run=reports.G4970_RUN, name='source-generation-006890', generation=6890))
        second = dict(contract='restart-g8031-preparation/1.0.0', generation=8031,
                      source=dict(name='generation-007570', generation=7570))
        self.state.update(evaluations=[], origin={}, g7119_restart=first, g8031_restart=second)
        for iteration in (8028, 8029, 8030, 8031):
            self.put(f'{self.run}/iteration-{iteration}/report.json', dict(iteration=iteration, timings=dict(iteration_seconds=1)))
        self.put(f'{self.run}/retention-history.json', {})
        for generation, latest in ((8031, [8028, 8029]), (8032, [8029, 8031])):
            with self.subTest(generation=generation):
                self.put(f'{self.run}/state.json', dict(self.state, iteration=generation))
                _, manifest = self.export(output=f'results/g{generation}')
                self.assertEqual(manifest['latest_iterations'], latest)
                self.assertEqual(manifest['training_restart'], dict(generation=8031, skipped_iteration=8030,
                                                                    source=second['source']))
                self.assertEqual(manifest['earlier_training_restarts'],
                                 [dict(generation=7119, skipped_iteration=7118, source=first['source'])])
                paths = {entry['path'] for entry in manifest['files'] + manifest['reused_files']}
                self.assertNotIn('iteration-8030/report.json', paths)

    def test_continue_cli_exports_the_consolidated_run_and_import_receipt(self):
        self.run = reports.G6190_RUN
        old_weight = f'{reports.G4970_RUN}/population/weights-source.pt'
        weight = f'{self.run}/population/weights-source.pt'
        digest = reports.checksum(b'weights')
        checkpoint = dict(path=old_weight, sha256=digest)
        slot = self.rating_slot(7530)
        self.state.update(origin={}, evaluations=[], iteration=7536,
                          ratings=dict(slots=[slot], agents={'source-generation-006890': dict(checkpoint=checkpoint)}))
        self.put(f'{self.run}/state.json', self.state)
        self.export(output='results/before-import')

        backup = f'{self.run}/configuration-history/run-imports-g7536/state-before.json'
        self.put(backup, self.state)
        checkpoint['path'] = weight
        self.put(weight, b'weights')
        receipt_name = '.retention/imported-dependencies.json'
        receipt = self.put(f'{self.run}/{receipt_name}', dict(contract='run-imports/1.0.0', imports=[
            dict(generation=7536, entries=[dict(source=old_weight, path=weight, sha256=digest, placed='linked')],
                 backup=backup, left=[])]))
        self.put(f'{self.run}/.retention/outside-pins.json', dict(internal=True))
        self.state['iteration'] = 7546
        state = self.put(f'{self.run}/state.json', self.state)
        history = {'iteration-7536/report.json': dict(summary=dict(iteration=7536, cleanup=dict(reference_scope='run')))}
        self.put(f'{self.run}/retention-history.json', history)
        for iteration in (7544, 7545, 7546):
            self.put(f'{self.run}/iteration-{iteration}/report.json', dict(iteration=iteration,
                timings=dict(iteration_seconds=1), iteration_gc=dict(process=dict(pid=1234))))

        command = [sys.executable, '-B', str(ROOT/'scripts/reports/export-training-reports.py'),
                   '--root', str(self.root), '--continue', '--no-push']
        output = 'results/after-import'
        completed = subprocess.run([*command, '--output', output], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        bundle = self.root / output
        manifest = reports.load_json(bundle/'export-manifest.json')
        self.assertEqual(manifest['run'], self.run)
        self.assertEqual(manifest['committed_generation'], 7546)
        self.assertEqual(manifest['latest_iterations'], [7544, 7545])
        self.assertEqual(manifest['rating_slot_generation'], 7530)
        self.assertFalse(manifest['missing'])
        self.assertEqual((bundle/'state.json').read_bytes(), state.read_bytes())
        self.assertEqual(reports.load_json(bundle/'retention-history.json'), history)
        self.assertEqual(reports.load_json(bundle/'iteration-7545/report.json')['iteration_gc']['process']['pid'], 1234)
        self.assertEqual((bundle/receipt_name).read_bytes(), receipt.read_bytes())
        self.assertTrue(any(e['path'].endswith('generation-007530/report.json') and e['previous_export'] == 'results/before-import'
                            for e in manifest['reused_files']))
        self.assertFalse((bundle/'iteration-7546').exists())
        self.assertFalse((bundle/'configuration-history').exists())
        self.assertFalse((bundle/'.retention/outside-pins.json').exists())
        self.assertFalse(any(bundle.rglob('*.pt')))
        _, again = self.export(output='results/after-import-again', continue_export=True)
        self.assertTrue(any(e['path'] == receipt_name and e['previous_export'] == output for e in again['reused_files']))

    def test_g4970_continue_uses_seed_receipt_without_ancestor_directories(self):
        seed_path='artifacts/step5/joint7-v11-2-g1290-trained-restart/seed/manifest.json'
        raw=reports.encode(dict(seed_generation=1290))
        expected=reports.checksum(raw)
        self.put('results/older-branch/fresh-start.json',raw)
        self.put('results/older-branch/export-manifest.json',dict(format=reports.FORMAT,
            run=reports.DEFAULT_RUN,committed_generation=1730,
            files=[dict(path='fresh-start.json',source=seed_path,sha256=expected)]))
        self.run=reports.G4970_RUN
        self.state.update(iteration=5686,evaluations=[])
        self.state['signature']['config']['fresh_selfplay_seed']=dict(manifest=seed_path,sha256=expected)
        state=self.put(self.run+'/state.json',self.state)
        self.put(self.run+'/iteration-5685/report.json',dict(iteration=5685,timings=dict(iteration_seconds=1)))
        output,manifest=self.export(output='results/g5686',continue_export=True)
        self.assertEqual(manifest['committed_generation'],5686)
        self.assertTrue((output/'iteration-5685/report.json').is_file())
        self.assertEqual((output/'fresh-start.json').read_bytes(),raw)
        self.assertEqual((output/'state.json').read_bytes(),state.read_bytes())
        self.put(seed_path,b'{}')
        self.put('results/older-branch/fresh-start.json',b'{}')
        self.put('results/g5686/fresh-start.json',b'{}')
        output,manifest=self.export(output='results/g5686-without-seed',continue_export=True)
        self.assertFalse((output/'fresh-start.json').exists())
        self.assertIn(seed_path,{e['source'] for e in manifest['missing']})

    def test_current_restart_follows_both_ancestors_for_the_original_seed(self):
        original='artifacts/step5/joint7-v11-2-g1290-trained-restart'
        parent='artifacts/step5/joint7-v11-2-g1290-restart-g1290'
        self.run=reports.DEFAULT_RUN;self.state['evaluations']=[]
        seed=self.put(original+'/seed/manifest.json',dict(seed_generation=1290))
        self.state['signature']['config']['fresh_selfplay_seed']=dict(manifest=original+'/seed/manifest.json',
            sha256=reports.checksum(seed.read_bytes()))
        self.put(self.run+'/state.json',self.state)
        for source,destination in ((original,parent),(parent,self.run)):
            self.put(destination+'/branch-restart.json',dict(complete=True,binding=dict(
                contract='rust-branch-restart/1.0.0',source_run=source,destination_run=destination)))
        completed=subprocess.run([sys.executable,str(ROOT/'scripts/reports/export-training-reports.py'),'--root',str(self.root),
            '--output','results/current-restart','--continue','--no-push'],capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stderr)
        output=self.root/'results/current-restart'
        self.assertEqual(reports.load_json(output/'export-manifest.json')['run'],self.run)
        self.assertEqual((output/'fresh-start.json').read_bytes(),seed.read_bytes())
        _,again=self.export(output='results/current-again',continue_export=True)
        self.assertIn('fresh-start.json',{e['path'] for e in again['reused_files']})

    def test_trained_restart_default_cli_and_incremental_manual_panel_overrides(self):
        self.run=reports.DEFAULT_RUN
        receipt=dict(seed_generation=1290,history_through=1330)
        seed=self.put(self.run+'/seed/manifest.json',receipt)
        auth=dict(contract='trained-selfplay-startup/1.0.0',authority='user',generation=0)
        retired={name:dict(contract='manual-training-qualification/1.0.0',kind='manual_override',
            generation=0,panel=name,authorization=auth,measured=False) for name in ('il-panel','v4-panel')}
        self.state=dict(format='step5-recovery-league/2.2.0',iteration=1,games_done=320,
            signature=dict(implementation='recorded-source',config=dict(fresh_selfplay_seed=dict(
                manifest=self.run+'/seed/manifest.json',sha256=reports.checksum(seed.read_bytes())))),
            ratings=dict(slots=[],startup_override=auth,panel_gates=dict(retired=retired),
                coverage=dict(activated=dict(generation=0,manual_override=auth))),
            startup_initialization=dict(authorization=auth,measured_qualification=False),
            auxiliary_initialization=dict(kind='fresh',generation=0))
        self.put(self.run+'/state.json',self.state)
        self.put(self.run+'/retention-history.json',{})
        self.put(self.run+'/iteration-0000/report.json',dict(iteration=0,
            timings=dict(iteration_seconds=1),local_scoring_auxiliary=dict(fitting_steps=32,encoder_scale=0.)))
        self.put(self.run+'/seed/weights.pt',b'not a report')
        source_before={p:p.read_bytes() for p in (self.root/self.run).rglob('*') if p.is_file()}
        def cli(output):
            completed=subprocess.run([sys.executable,str(ROOT/'scripts/reports/export-training-reports.py'),
                '--root',str(self.root),'--output',output,'--continue','--no-push'],capture_output=True,text=True)
            self.assertEqual(completed.returncode,0,completed.stderr)
            directory=self.root/output
            return directory,reports.load_json(directory/'export-manifest.json')
        output,manifest=cli('results/restart-first')
        self.assertEqual(manifest['run'],self.run)
        self.assertEqual(manifest['committed_generation'],1)
        self.assertEqual(manifest['latest_iterations'],[0])
        self.assertIsNone(manifest['rating_slot_generation'])
        self.assertEqual(manifest['reused_files'],[])
        self.assertEqual(manifest['missing'],[])
        self.assertEqual(reports.load_json(output/'fresh-start.json'),receipt)
        self.assertEqual(reports.load_json(output/'state.json'),self.state)
        self.assertFalse((output/'ratings/slots').exists())
        self.assertFalse(list(output.rglob('*.pt')))
        self.assertEqual(source_before,{p:p.read_bytes() for p in source_before})
        self.advance_run(2)
        output,manifest=cli('results/restart-next')
        self.assertEqual(manifest['committed_generation'],2)
        self.assertEqual(manifest['latest_iterations'],[0,1])
        self.assertTrue((output/'iteration-0001/report.json').exists())
        reused={entry['path'] for entry in manifest['reused_files']}
        self.assertIn('fresh-start.json',reused)
        self.assertIn('iteration-0000/report.json',reused)

    def assert_exported(self, entry, raw, source):
        self.assertEqual(len(raw),entry['bytes'])
        self.assertEqual(reports.checksum(raw),entry['sha256'])
        if entry.get('transform') in (reports.COMPACT_JSON,reports.GZIP_JSON):
            decoded=gzip.decompress(raw) if entry['transform']==reports.GZIP_JSON else raw
            original=gzip.decompress(source) if source[:2]==b'\x1f\x8b' else source
            self.assertEqual(json.loads(decoded),json.loads(original))
            self.assertEqual(entry['source_bytes'],len(source))
            self.assertEqual(entry['source_sha256'],reports.checksum(source))
            if entry['transform']==reports.GZIP_JSON:
                self.assertEqual(entry['uncompressed_bytes'],len(decoded))
                self.assertEqual(entry['uncompressed_sha256'],reports.checksum(decoded))
        else:self.assertEqual(raw,source)

    def test_history_minifies_without_changing_tokens_or_run_bytes(self):
        # Keep duplicate keys, exact numeric tokens, Unicode, whitespace inside
        # strings, escaped quotes and odd/even runs of backslashes intact.
        compact=(r'{"text":"space  tab\t line\n quote\" slash\\","tricky":"\\\" ",'
                 r'"end":"two\\","number":0.12345678901234567890123456789,'
                 r'"large":123456789012345678901234567890,"negative":-0.0,'
                 r'"exp":1e+099,"same":1,"same":2,"unicode":"\u4e2d 中文"}').encode('utf-8')
        raw=b'\xef\xbb\xbf \r\n'+compact.replace(b',',b',\r\n\t ')+b'\r\n '
        path=self.put(self.run+'/retention-history.json',raw)
        output,manifest=self.export()
        saved=(output/'retention-history.json.gz').read_bytes()
        self.assertEqual(gzip.decompress(saved),compact+b'\n')
        self.assertFalse((output/'retention-history.json').exists())
        self.assertEqual(reports.load_json(output/'retention-history.json'),json.loads(compact))
        self.assertEqual(reports.load_json(output/'retention-history.json.gz'),json.loads(compact))
        entry=next(e for e in manifest['files'] if e['path']=='retention-history.json.gz')
        self.assert_exported(entry,saved,raw);self.assertLess(entry['bytes'],entry['source_bytes'])
        self.assertEqual(path.read_bytes(),raw)
        self.assertEqual((output/'state.json').read_bytes(),(self.root/self.run/'state.json').read_bytes())

    def test_continue_reuses_compact_history_after_source_formatting_change(self):
        original,first=self.export(output='results/history-first')
        before=(original/'retention-history.json.gz').read_bytes()
        path=self.root/self.run/'retention-history.json'
        raw=path.read_bytes()+b' \r\n\t ';path.write_bytes(raw)
        output,manifest=self.export(output='results/history-next',continue_export=True)
        self.assertFalse((output/'retention-history.json.gz').exists())
        entry=next(e for e in manifest['reused_files'] if e['path']=='retention-history.json.gz')
        self.assertEqual(entry['previous_export'],'results/history-first')
        self.assert_exported(entry,before,raw)
        old=next(e for e in first['files'] if e['path']=='retention-history.json.gz')
        self.assertNotEqual(old['source_sha256'],entry['source_sha256'])
        self.assertEqual(old['sha256'],entry['sha256'])
        self.put(self.run+'/retention-history.json',{'changed':True})
        output,manifest=self.export(output='results/history-changed',continue_export=True)
        self.assertEqual(reports.load_json(output/'retention-history.json'),{'changed':True})
        self.assertNotIn('retention-history.json.gz',{e['path'] for e in manifest['reused_files']})

    def test_loads_plain_and_gzip_history_and_exports_deterministically(self):
        path=self.root/self.run/'retention-history.json'
        source=path.read_bytes();value=reports.load_json(path)
        first,_=self.export(output='results/plain-source')
        compressed=path.with_suffix('.json.gz')
        compressed.write_bytes(reports.compress_history(source));path.unlink()
        before=compressed.read_bytes()
        self.assertEqual(reports.load_json(path),value)
        self.assertEqual(reports.load_json(compressed),value)
        output,manifest=self.export(output='results/gzip-source')
        saved=(output/'retention-history.json.gz').read_bytes()
        self.assertEqual(saved,(first/'retention-history.json.gz').read_bytes())
        self.assertEqual(saved[4:8],b'\0'*4)
        self.assertEqual(saved[9],255)
        self.assertEqual(compressed.read_bytes(),before)
        entry=next(e for e in manifest['files'] if e['path']=='retention-history.json.gz')
        self.assertEqual(entry['source'],self.run+'/retention-history.json.gz')
        self.assert_exported(entry,saved,before)
        self.assertNotIn(self.run+'/retention-history.json',{m['source'] for m in manifest['missing']})
        self.assertNotIn(57,manifest['uncompacted_iterations'])

    def test_corrupt_compressed_history_is_rejected_before_publication(self):
        path=self.root/self.run/'retention-history.json';path.unlink()
        compressed=self.put(self.run+'/retention-history.json.gz',b'not gzip')
        with self.assertRaises(OSError):
            self.export(output='results/corrupt-history')
        self.assertFalse((self.root/'results/corrupt-history').exists())
        compressed.write_bytes(reports.compress_history(b'not JSON'))
        with self.assertRaises(ValueError):
            self.export(output='results/invalid-history')
        self.assertFalse((self.root/'results/invalid-history').exists())

    def test_pretty_legacy_history_is_replaced_without_touching_old_exports(self):
        for version in ('selfplay-report-export/1.0.0','selfplay-report-export/1.1.0','selfplay-report-export/1.2.0'):
            with self.subTest(version=version):
                original,old=self.export(output='results/legacy-'+version.split('/')[-1])
                raw=(self.root/self.run/'retention-history.json').read_bytes()
                (original/'retention-history.json.gz').unlink()
                path=original/'retention-history.json';path.write_bytes(raw)
                old['format']=version
                entry=next(e for e in old['files'] if e['path']=='retention-history.json.gz')
                for key in ('source_bytes','source_sha256','transform','uncompressed_bytes','uncompressed_sha256'):entry.pop(key)
                entry.update(path='retention-history.json',bytes=len(raw),sha256=reports.checksum(raw))
                (original/'export-manifest.json').write_bytes(reports.encode(old))
        output,manifest=self.export(output='results/legacy-upgraded',continue_export=True)
        self.assertTrue((output/'retention-history.json.gz').is_file())
        self.assertEqual(manifest['format'],'selfplay-report-export/1.4.0')
        self.assertTrue(any(e['path']=='state.json' for e in manifest['reused_files']))
        self.assertNotIn('retention-history.json.gz',{e['path'] for e in manifest['reused_files']})
        for folder in ('1.0.0','1.1.0','1.2.0'):
            self.assertEqual((self.root/('results/legacy-'+folder)/'retention-history.json').read_bytes(),raw)

    def test_compact_history_source_reformat_during_publication_aborts(self):
        original_encode=reports.encode;path=self.root/self.run/'retention-history.json'
        def concurrent_write(value):
            if value.get('format')==reports.FORMAT:path.write_bytes(path.read_bytes()+b' ')
            return original_encode(value)
        with patch.object(reports,'encode',side_effect=concurrent_write):
            with self.assertRaisesRegex(ValueError,'Report changed during export'):
                self.export(output='results/incomplete-history')
        self.assertFalse((self.root/'results/incomplete-history').exists())

    def test_continue_checks_compact_history_bytes_and_reused_dependency(self):
        original,_=self.export(output='results/compact-first')
        prior=original/'retention-history.json.gz';prior.write_bytes(b'{"tampered":true}\n')
        output,manifest=self.export(output='results/compact-second',continue_export=True)
        self.assertTrue((output/'retention-history.json.gz').is_file())
        self.assertTrue(any('Previous report unavailable or changed' in w for w in manifest['warnings']))
        original_encode=reports.encode;prior=output/'retention-history.json.gz'
        def concurrent_write(value):
            if value.get('format')==reports.FORMAT:prior.write_bytes(b'{}\n')
            return original_encode(value)
        with patch.object(reports,'encode',side_effect=concurrent_write):
            with self.assertRaisesRegex(ValueError,'Previous report changed during export'):
                self.export(output='results/incomplete-dependency',continue_export=True)
        self.assertFalse((self.root/'results/incomplete-dependency').exists())

    def test_local_scoring_contract_receipt_metrics_without_payload_cache(self):
        self.state['signature']['config']['local_scoring_auxiliary']={'mode':'apply'}
        receipt={k:{} for k in ('origin','checkpoint','old_schedule','old_epoch_control','cleanup')}
        receipt.update(contract='local-scoring-adoption/1.0.0',config_sha256='a'*64,
            old_cache_receipts_sha256='b'*64,new_origin=60,next_phase=68,cleanup_complete=True,
            old_cache_files=[dict(path='.ppg-eight-cache/generation-000060.critic.npy',bytes=10)],
            old_cache_metadata=dict(path='local-scoring/adoption-g000060.json',sha256='c'*64,bytes=20))
        self.state['local_scoring_adoption']=receipt;self.put(self.run+'/state.json',self.state)
        runtime=self.put('training/runtime/local-scoring/ordinary/runtime.json',dict(contract='fixture'))
        self.put(self.run+'/.ppg-eight-cache/generation-000060.local-scoring.json',dict(dense='excluded'))
        metric=dict(mode='apply',shared_gradient_scale=.2,retained=dict(rows=20))
        report=self.put(self.run+'/iteration-0059/report.json',dict(iteration=59,local_scoring_auxiliary=metric))
        output,manifest=self.export()
        compact=json.loads((output/'local-scoring-adoption.json').read_text())
        self.assertNotIn('old_cache_files',compact);self.assertEqual(compact['old_cache_metadata'],receipt['old_cache_metadata'])
        self.assertEqual((output/'contracts/local-scoring-runtime.json').read_bytes(),runtime.read_bytes())
        self.assertEqual((output/'iteration-0059/report.json').read_bytes(),report.read_bytes())
        self.assertFalse((output/'.ppg-eight-cache').exists())
        self.assertIn('local-scoring-adoption.json',manifest['generated'])

    def test_committed_temperature_comparison_and_evidence_are_exported(self):
        directory=self.run+'/ratings/temperature/generation-000050/'
        spec=self.put(directory+'spec.json',dict(temperatures=[1.,.7]))
        games=self.put(directory+'games.jsonl',b'{"setup":1}\n')
        reference=lambda p:dict(path=p.relative_to(self.root).as_posix(),sha256=reports.checksum(p.read_bytes()))
        report=self.put(directory+'report.json',dict(spec=reference(spec),records=reference(games)))
        self.state['temperature_ratings']=[dict(generation=50,report=reference(report))]
        self.put(self.run+'/state.json',self.state)
        output,_=self.export()
        for path in (spec,games,report):
            self.assertEqual((output/path.relative_to(self.root/self.run)).read_bytes(),path.read_bytes())

    def test_entropy_hotfix_report_is_exported_unchanged(self):
        data=dict(applied=True,generation=60,fixed_floor_ratio=.95,
                  floor_before={'canal_action':.8},floor_after={'canal_action':.95},
                  branch_rate_per_eligible_decision=.015)
        path=self.put(self.run+'/exploration/hotfix-report.json',data)
        output,_=self.export()
        self.assertEqual((output/'exploration/hotfix-report.json').read_bytes(),path.read_bytes())

    def test_group_floor_hotfix_report_is_exported_unchanged(self):
        data=dict(applied=True,generation=410,branch_rate_per_eligible_decision=.005,
                  fixed_floor_ratio_by_group=dict(canal_action=.95,canal_other=.9,rail_action=.95,rail_other=.9))
        path=self.put(self.run+'/exploration/group-floors-hotfix-report.json',data)
        output,_=self.export()
        self.assertEqual((output/'exploration/group-floors-hotfix-report.json').read_bytes(),path.read_bytes())

    def test_active_policy_anchor_cache_and_fit_are_exported_without_dense_arrays(self):
        reference=lambda p:dict(path=p.relative_to(self.root).as_posix(),sha256=reports.checksum(p.read_bytes()))
        dense=self.put(self.run+'/policy-anchor/probabilities/current.npz',b'large probabilities')
        cache=self.put(self.run+'/policy-anchor/probabilities/current.json',dict(probabilities=reference(dense)))
        folder=self.run+'/ratings/slots/generation-000030/'
        fit={key:reference(self.put(folder+key+'.json',dict(generation=30))) for key in ('report','spec')}
        fit['bootstrap']=reference(self.put(folder+'bootstrap.npz',b'large bootstrap'))
        hotfix=self.put(self.run+'/policy-anchor/hotfix-report.json',dict(applied=True))
        self.state['policy_anchor']=dict(active=dict(cache=reference(cache),fit=fit))
        self.put(self.run+'/state.json',self.state)
        output,_=self.export()
        for p in (cache,hotfix,*[self.root/fit[k]['path'] for k in ('report','spec')]):
            self.assertEqual((output/p.relative_to(self.root/self.run)).read_bytes(),p.read_bytes())
        self.assertFalse(any(p.suffix=='.npz' for p in output.rglob('*')))

    def test_collects_latest_two_all_evaluations_and_il_ancestry_preserving_bytes(self):
        self.put(self.run + '/best.json', {'generation': 0})
        self.put(self.run + '/generation-0060.pt', b'large checkpoint excluded')
        self.put(self.run + '/iteration-0059/games.jsonl.gz', b'replay excluded')
        self.put(self.run + '/iteration-0059/games.jsonl.gz.features.json', {'excluded': True})
        self.put(self.run + '/iteration-0059/teacher/receipt.json', {'qualified': 10})
        self.put(self.run + '/iteration-0059/profile-collection/report.json', {'excluded': True})
        for panel in ('champion-00019200', 'monitor-0003', 'broader-0001'):
            self.put(f'{self.run}/evaluations/{panel}/report.json', {'panel': panel})
            self.put(f'{self.run}/evaluations/{panel}/spec.json', {'seeds': [1, 2]})
        self.put('artifacts/step5/il/state.json', {'signature': {'parent_imitation': {'bc_run': 'artifacts/step5/parent'}}})
        self.put('artifacts/step5/il/report.json', {'epochs': 6})
        self.put('artifacts/step5/parent/state.json', {'signature': {}})
        self.put('artifacts/step5/parent/report.json', {'epochs': 5})
        before = {p: p.read_bytes() for p in (self.root / 'artifacts').rglob('*') if p.is_file()}
        output, manifest = self.export()
        self.assertTrue(output.name.startswith('example-g0060-'))
        self.assertEqual(manifest['latest_iterations'], [58, 59])
        self.assertEqual(manifest['missing'], [])
        self.assertTrue((output / 'iteration-0058/report.json').is_file())
        self.assertTrue((output / 'iteration-0059/teacher/receipt.json').is_file())
        self.assertTrue((output / 'evaluations/broader-0001/spec.json').is_file())
        self.assertTrue((output / 'lineage/artifacts/step5/parent/report.json').is_file())
        self.assertFalse((output / 'iteration-0057').exists())
        self.assertFalse((output / 'iteration-0060').exists())
        self.assertFalse(any(p.suffix in ('.pt', '.npz') for p in output.rglob('*')))
        self.assertEqual([p.relative_to(output).as_posix() for p in output.rglob('*.gz')],
                         ['retention-history.json.gz'])
        self.assertFalse(any('features' in p.name or 'profile-collection' in p.parts for p in output.rglob('*')))
        for entry in manifest['files']:
            raw = (output / entry['path']).read_bytes()
            self.assert_exported(entry,raw,before[self.root / entry['source']])
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_completed_il_critic_upgrade_receipt_and_original_reports_are_exported(self):
        self.put(self.run+'/evaluations/monitor-0003/report.json',{})
        self.put(self.run+'/evaluations/monitor-0003/spec.json',{})
        self.put('artifacts/step5/il/upgrade.json', dict(contract='completed-il-critic-upgrade/1.0.0',
            parent=dict(bc_run='artifacts/step5/parent')))
        self.put('artifacts/step5/il/candidate.pt',b'weights excluded')
        self.put('artifacts/step5/parent/state.json',dict(signature={}))
        self.put('artifacts/step5/parent/report.json',dict(epochs=20))
        output,manifest=self.export()
        self.assertEqual(manifest['missing'],[])
        self.assertTrue((output/'lineage/artifacts/step5/il/upgrade.json').exists())
        self.assertTrue((output/'lineage/artifacts/step5/parent/report.json').exists())
        self.assertFalse(any(p.suffix=='.pt' for p in output.rglob('*')))
        self.assertEqual(json.loads((output / 'recorded-config.json').read_text()), self.state['signature']['config'])

    def test_missing_reports_are_explicit_not_reconstructed_from_summaries(self):
        (self.root / self.run / 'iteration-0058/report.json').unlink()
        output, manifest = self.export(output='results/snapshot')
        missing = {x['source'] for x in manifest['missing']}
        self.assertIn(self.run + '/iteration-0058/report.json', missing)
        self.assertIn(self.run + '/evaluations/monitor-0003/report.json', missing)
        self.assertIn('artifacts/step5/il/report.json', missing)
        self.assertFalse((output / 'iteration-0058/report.json').exists())

    def test_interrupted_cleanup_includes_older_uncompacted_report_without_pending_iteration(self):
        self.put(self.run+'/retention-history.json',{})
        original=(self.root/self.run/'iteration-0057/report.json').read_bytes()
        output,manifest=self.export()
        self.assertEqual(manifest['latest_iterations'],[58,59])
        self.assertEqual(manifest['uncompacted_iterations'],[57])
        self.assertEqual((output/'iteration-0057/report.json').read_bytes(),original)
        self.assertFalse((output/'iteration-0060').exists())

    def test_never_overwrites_existing_output_or_accepts_escaped_paths(self):
        sentinel = self.put('results/existing/keep.json', b'unchanged')
        for output in ('results/existing', 'artifacts/export', '../outside', 'results/../../outside'):
            with self.assertRaises(ValueError):
                self.export(output=output)
        self.assertEqual(sentinel.read_bytes(), b'unchanged')

    def test_detects_changed_source_and_does_not_publish_partial_bundle(self):
        original_encode = reports.encode

        def concurrent_write(value):
            if value.get('format') == reports.FORMAT:
                updated = dict(self.state, iteration=61)
                (self.root / self.run / 'state.json').write_bytes(original_encode(updated))
            return original_encode(value)

        with patch.object(reports, 'encode', side_effect=concurrent_write):
            with self.assertRaisesRegex(ValueError, 'changed during export'):
                self.export(output='results/snapshot')
        self.assertFalse((self.root / 'results/snapshot').exists())
        self.assertEqual(list((self.root / 'results').iterdir()), [])

    def test_more_iterations_external_panels_and_receipt_mismatch_are_recorded(self):
        self.state['evaluations'][0]['report_sha256'] = 'old-receipt'
        self.put(self.run + '/state.json', self.state)
        self.put(self.run + '/evaluations/monitor-0003/report.json', {'pruned': True})
        self.put('artifacts/comparison/report.json', {'candidate': 'generation60'})
        output, manifest = self.export(latest=3, extras=['artifacts/comparison'])
        self.assertTrue((output / 'iteration-0057/report.json').exists())
        self.assertTrue((output / 'related/artifacts/comparison/report.json').exists())
        self.assertEqual(len(manifest['warnings']), 1)
        entry = next(x for x in manifest['files'] if x['path'] == 'evaluations/monitor-0003/report.json')
        self.assertFalse(entry['matches_recorded_sha256'])

    def test_absent_run_is_not_created(self):
        with self.assertRaisesRegex(ValueError, 'does not exist'):
            reports.export(self.root, 'artifacts/missing')
        self.assertFalse((self.root / 'artifacts/missing').exists())

    def test_compacted_rating_history_is_copied_with_exact_bytes_and_checksum(self):
        raw=reports.encode(dict(format='plackett-luce-history/1.0.0',slots=[dict(generation=10)],games=[]))
        path=self.put(self.run+'/ratings/history-'+reports.checksum(raw)+'.json',raw)
        self.state['ratings']=dict(slots=[],archive=dict(path=path.relative_to(self.root).as_posix(),sha256=reports.checksum(raw)))
        self.put(self.run+'/state.json',self.state)
        output,manifest=self.export()
        self.assertEqual((output/path.relative_to(self.root/self.run)).read_bytes(),raw)
        self.assertTrue(any(e['source']==path.relative_to(self.root).as_posix() for e in manifest['files']))
        path.write_bytes(raw+b' ')
        with self.assertRaisesRegex(ValueError,'Archived rating evidence changed'):
            self.export(output='results/tampered-archive')

    def modern_run(self, generation):
        self.run = 'artifacts/step5/joint7-v11-1-grouped-lr'
        il_run = 'artifacts/step5/features4-v11-1-batch7-il'
        controller = dict(contract='ppo-categorical-kl-lr/1.1.0', mode='apply',
            kl=.006, median_kl=.005, steps_done=8, steps_planned=8,
            multiplier_before=1.0, multiplier_after=1.0, decision='hold',
            reason='target_band', effective_lr=6e-6,
            health=dict(anchor_distance=.12, anchor_budget=.15,
                anchor_group_budget=.30, anchor_group_min_positions=64,
                anchor_groups={name:dict(positions=512, anchor_distance=.12, status='ok')
                    for name in ('canal_early', 'canal_late', 'rail_early', 'rail_late')}))
        self.state = dict(format='step5-recovery-league/2.2.0', iteration=generation,
            games_done=320 * generation, origin=dict(bc_run=il_run), evaluations=[],
            signature=dict(implementation='v11-1-grouped-source', config=dict(
                selfplay_recipe='latest-model-selfplay/2.0.0', teacher_enabled=False,
                exploration=.08, population=dict(recent=4, anchors=12),
                curriculum=[dict(until=None, selfplay=60, historical=30, legacy=10)],
                ppo_lr_controller=dict(contract=controller['contract'], mode='apply',
                    anchor_kl_budget=.15, anchor_group_kl_budget=.30, anchor_group_min_positions=64))))
        self.put(self.run + '/state.json', self.state)
        self.put(il_run + '/state.json', {'signature': {}})
        self.put(il_run + '/report.json', {'epochs': 10, 'complete': True})
        for iteration in range(max(0, generation - 2), generation):
            self.put(f'{self.run}/iteration-{iteration:04d}/report.json', dict(
                iteration=iteration, actor=dict(lr_controller=controller,
                    sample_usage=dict(actor_distinct_used=100, actor_unused_eligible=5)),
                sampling=dict(learner_trajectories=1024, by_composition=dict(
                    selfplay=dict(tables=192, learner_trajectories=768),
                    historical=dict(tables=96, learner_trajectories=192),
                    legacy=dict(tables=32, learner_trajectories=64))),
                search=dict(enabled=False, collection_count=0, optimizer_steps=0),
                timings=dict(iteration_seconds=100)))
        return controller

    def test_explicit_cli_exports_older_run_and_keeps_completed_il_name(self):
        controller = self.modern_run(generation=1)
        # An explicitly null gate must also work for a gate-disabled run.
        self.state['champion_gate'] = None
        self.put(self.run + '/state.json', self.state)
        before = {p: p.read_bytes() for p in (self.root / 'artifacts').rglob('*') if p.is_file()}
        completed = subprocess.run([sys.executable, str(ROOT / 'scripts/reports/export-training-reports.py'),
            '--root', str(self.root), '--run', self.run, '--no-push'], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        outputs = list((self.root / 'results').iterdir())
        self.assertEqual(len(outputs), 1)
        output = outputs[0]
        self.assertTrue(output.name.startswith('joint7-v11-1-grouped-lr-g0001-'))
        manifest = json.loads((output / 'export-manifest.json').read_text())
        self.assertEqual(manifest['run'], self.run)
        self.assertEqual(manifest['latest_iterations'], [0])
        self.assertEqual(manifest['missing'], [dict(source=self.run + '/retention-history.json',
            reason='Retained iteration trends')])
        self.assertEqual(manifest['warnings'], [])
        report = json.loads((output / 'iteration-0000/report.json').read_text())
        self.assertEqual(report['actor']['lr_controller'], controller)
        self.assertFalse(report['search']['enabled'])
        il_report = output / 'lineage/artifacts/step5/features4-v11-1-batch7-il/report.json'
        self.assertEqual(il_report.read_bytes(), before[self.root / self.state['origin']['bc_run'] / 'report.json'])
        self.assertFalse((output / 'evaluations').exists())
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_full_and_compact_grouped_lr_fields_are_preserved(self):
        controller = self.modern_run(generation=3)
        history = {'iteration-0000/report.json': dict(sha256='retired-full-report',
            summary=dict(summary_version=5, actor=dict(lr_controller=controller),
                search=dict(enabled=False), sampling=dict(learner_trajectories=1024)))}
        self.put(self.run + '/retention-history.json', history)
        self.put(self.run + '/iteration-0003/report.json', {'iteration': 3, 'pending': True})
        output, manifest = self.export()
        self.assertEqual(manifest['latest_iterations'], [1, 2])
        self.assertEqual(manifest['missing'], [])
        self.assertFalse((output / 'iteration-0003').exists())
        self.assertEqual(reports.load_json(output / 'retention-history.json'), history)
        for entry in manifest['files']:
            self.assert_exported(entry,(output / entry['path']).read_bytes(),(self.root / entry['source']).read_bytes())
        config = json.loads((output / 'recorded-config.json').read_text())
        self.assertEqual(config, self.state['signature']['config'])
        self.assertEqual(config['ppo_lr_controller']['anchor_kl_budget'], .15)
        self.assertEqual(config['ppo_lr_controller']['anchor_group_kl_budget'], .30)
        report = json.loads((output / 'iteration-0002/report.json').read_text())
        self.assertEqual(report['actor']['lr_controller'], controller)
        self.assertEqual(report['actor']['sample_usage']['actor_unused_eligible'], 5)
        self.assertEqual(report['sampling']['by_composition']['historical']['learner_trajectories'], 192)

    def test_windows_publication_retries_transient_handle_error(self):
        stage = self.put('stage/report.json', {'original': True}).parent
        output = self.root / 'published'
        error = PermissionError('temporary Windows handle')
        error.winerror = 32
        original_rename = Path.rename
        def rename(path, destination):
            if mocked_rename.call_count == 1:
                raise error
            return original_rename(path, destination)
        with patch.object(reports, 'os') as system, patch.object(reports.time, 'sleep') as sleep:
            system.name = 'nt'
            with patch.object(Path, 'rename', autospec=True, side_effect=rename) as mocked_rename:
                reports.publish(stage, output)
                self.assertEqual(mocked_rename.call_count, 2)
            sleep.assert_called_once_with(.05)
        self.assertEqual(json.loads((output / 'report.json').read_text()), {'original': True})
        self.assertFalse(stage.exists())

    def test_fixed_il_probe_reports_are_included_without_validation_tensors(self):
        self.modern_run(generation=1)
        self.put(self.run+'/il-kl/manifest.json',dict(format='fixed-il-kl-probe/1.0.0',probe_hash='fixed',
            cache=dict(path=self.run+'/il-kl/probe.npz')))
        self.put(self.run+'/il-kl/initial-report.json',dict(generation=0,measurement=dict(kl_mean=0.)))
        self.put(self.run+'/il-kl/probe.npz',b'dense validation tensors excluded')
        self.put(self.run+'/il-kl/.prepared/shard.json',dict(excluded=True))
        output,manifest=self.export()
        self.assertTrue((output/'il-kl/manifest.json').is_file())
        self.assertTrue((output/'il-kl/initial-report.json').is_file())
        self.assertFalse((output/'il-kl/probe.npz').exists())
        self.assertFalse((output/'il-kl/.prepared').exists())
        self.assertEqual(len([e for e in manifest['files'] if e['path'].startswith('il-kl/')]),2)

    def test_windows_publication_stops_if_output_appears_during_retry(self):
        stage = self.put('stage/report.json', {}).parent
        output = self.root / 'published'
        error = PermissionError('temporary Windows handle')
        error.winerror = 5
        def competing_export(path, destination):
            self.put('published/keep.json', {'sentinel': True})
            raise error
        with patch.object(reports, 'os') as system, patch.object(reports.time, 'sleep'):
            system.name = 'nt'
            with patch.object(Path, 'rename', autospec=True, side_effect=competing_export) as rename:
                with self.assertRaisesRegex(ValueError, 'Output appeared'):
                    reports.publish(stage, output)
                rename.assert_called_once()
        self.assertTrue((stage / 'report.json').is_file())
        self.assertEqual(json.loads((output / 'keep.json').read_text()), {'sentinel': True})

    def test_windows_publication_retry_is_bounded(self):
        stage = self.put('stage/report.json', {}).parent
        output = self.root / 'published'
        error = PermissionError('persistent Windows access error')
        error.winerror = 5
        with patch.object(reports, 'os') as system, patch.object(reports.time, 'sleep') as sleep:
            system.name = 'nt'
            with patch.object(Path, 'rename', autospec=True, side_effect=error) as rename:
                with self.assertRaisesRegex(PermissionError, 'persistent'):
                    reports.publish(stage, output)
                self.assertEqual(rename.call_count, 5)
            self.assertAlmostEqual(sum(call.args[0] for call in sleep.call_args_list), .75)
        self.assertFalse(output.exists())
        self.assertTrue((stage / 'report.json').is_file())

    def test_rating_outcomes_panels_and_curves_preserve_bytes_without_dense_caches(self):
        directory=self.run+'/ratings/slots/generation-000060'
        paths={
            'records':self.put(directory+'/games.jsonl',b'{"game_id":"held-out","slot":60}\n'),
            'panels':self.put(directory+'/panels.json',dict(qualified=None,reason='Review required')),
            'report':self.put(directory+'/report.json',dict(ratings={'generation-0':dict(points=0)})),
            'spec':self.put(directory+'/spec.json',dict(exploration=0)),
        }
        curve=self.put(directory+'/progress.svg',b'<svg xmlns="http://www.w3.org/2000/svg"/>\n')
        vp_curve=self.put(directory+'/progress_vp.svg',b'<svg xmlns="http://www.w3.org/2000/svg"><title>Self-play learner VP</title></svg>\n')
        vp_history=self.put(self.run+'/ratings/vp-history.json',dict(format='selfplay-vp-history/1.0.0',iterations=[]))
        teacher_curve=self.put(directory+'/progress_teacher_vp.svg',b'<svg xmlns="http://www.w3.org/2000/svg"><title>Teacher table VP</title></svg>\n')
        teacher_history=self.put(self.run+'/ratings/teacher-vp-history.json',dict(format='teacher-vp-history/1.0.0',iterations=[]))
        self.put(directory+'/bootstrap.npz',b'large dense bootstrap array')
        self.put(directory+'/game-000001.jsonl.gz',b'full replay')
        self.put(self.run+'/opponent-pool/probes/member.npz',b'large probability cache')
        self.state['ratings']=dict(slots=[dict(generation=60,**{
            key:dict(path=p.relative_to(self.root).as_posix(),sha256=reports.checksum(p.read_bytes()))
            for key,p in paths.items()})])
        self.state['quality_pool']=dict(members=[dict(q=-.2,p=.4)],max_members=24)
        self.put(self.run+'/state.json',self.state)
        output,manifest=self.export()
        for path in [*paths.values(),curve,vp_curve,vp_history,teacher_curve,teacher_history]:
            self.assertEqual((output/path.relative_to(self.root/self.run)).read_bytes(),path.read_bytes())
        self.assertFalse(any(p.suffix in ('.npz','.pt') for p in output.rglob('*')))
        self.assertEqual([p.relative_to(output).as_posix() for p in output.rglob('*.gz')],
                         ['retention-history.json.gz'])
        self.assertEqual(json.loads((output/'state.json').read_text())['quality_pool'],self.state['quality_pool'])
        paths['records'].write_bytes(b'{"changed":true}\n')
        with self.assertRaisesRegex(ValueError,'evidence changed'):self.export()

    def test_vp_curve_selects_latest_committed_slot_and_supports_incremental_export(self):
        self.state['ratings']=dict(slots=[self.rating_slot(50),self.rating_slot(60)])
        for generation in (50,60,70):
            self.put(f'{self.run}/ratings/slots/generation-{generation:06d}/progress_vp.svg',
                     f'<svg xmlns="http://www.w3.org/2000/svg"><title>g{generation}</title></svg>\n'.encode())
            self.put(f'{self.run}/ratings/slots/generation-{generation:06d}/progress_teacher_vp.svg',
                     f'<svg xmlns="http://www.w3.org/2000/svg"><title>Teacher VP g{generation}</title></svg>\n'.encode())
        history=self.put(self.run+'/ratings/vp-history.json',dict(committed_generation=60,iterations=[]))
        self.put(self.run+'/state.json',self.state)
        first,_=self.export(output='results/vp-first')
        names=['ratings/slots/generation-000060/progress_vp.svg','ratings/vp-history.json',
               'ratings/slots/generation-000060/progress_teacher_vp.svg']
        self.assertEqual([p.relative_to(first).as_posix() for p in first.rglob('progress_vp.svg')],names[:1])
        self.assertEqual([p.relative_to(first).as_posix() for p in first.rglob('progress_teacher_vp.svg')],names[2:])
        continued,manifest=self.export(output='results/vp-continued',continue_export=True)
        for name in names:
            self.assertFalse((continued/name).exists())
            item=next(e for e in manifest['reused_files'] if e['path']==name)
            self.assertEqual(item['previous_export'],'results/vp-first')
            self.assertEqual((first/name).read_bytes(),(self.root/self.run/name).read_bytes())
        self.assertEqual((first/'ratings/vp-history.json').read_bytes(),history.read_bytes())

    def advance_run(self, generation):
        self.state.update(iteration=generation, games_done=generation*320)
        self.put(self.run+'/state.json', self.state)
        self.put(f'{self.run}/iteration-{generation-1:04d}/report.json',
                 dict(iteration=generation-1, timings=dict(iteration_seconds=1)))

    def rating_slot(self, generation):
        directory=f'{self.run}/ratings/slots/generation-{generation:06d}'
        paths={key:self.put(directory+'/'+name, raw) for key,name,raw in (
            ('records','games.jsonl',b'{"heldout":true}\n'),
            ('panels','panels.json',dict(qualified=None)),
            ('report','report.json',dict(generation=generation)),
            ('spec','spec.json',dict(generation=generation)))}
        self.put(directory+'/progress.svg',b'<svg xmlns="http://www.w3.org/2000/svg"/>\n')
        return dict(generation=generation, **{
            key:dict(path=path.relative_to(self.root).as_posix(),sha256=reports.checksum(path.read_bytes()))
            for key,path in paths.items()})

    def test_source_suffixed_rating_slot_after_reward_migration_exports_and_reuses(self):
        slot=self.rating_slot(60);old=self.root/Path(slot['report']['path']).parent
        renamed=old.with_name(old.name+'-source-'+'a'*16);old.rename(renamed)
        for ref in (v for v in slot.values() if isinstance(v,dict)):
            ref['path']=(renamed/Path(ref['path']).name).relative_to(self.root).as_posix()
        self.state['ratings']=dict(slots=[slot]);self.put(self.run+'/state.json',self.state)
        output,manifest=self.export(output='results/source-slot')
        name=Path(slot['report']['path']).relative_to(self.run).as_posix()
        self.assertTrue((output/name).is_file());self.assertEqual(manifest['rating_slot_generation'],60)
        _,continued=self.export(output='results/source-slot-next',continue_export=True)
        self.assertIn(name,{e['path'] for e in continued['reused_files']})

    def test_invalid_source_suffix_does_not_bypass_rating_slot_identity(self):
        slot=self.rating_slot(60);old=self.root/Path(slot['report']['path']).parent
        renamed=old.with_name(old.name+'-source-invalid');old.rename(renamed)
        for ref in (v for v in slot.values() if isinstance(v,dict)):
            ref['path']=(renamed/Path(ref['path']).name).relative_to(self.root).as_posix()
        self.state['ratings']=dict(slots=[slot]);self.put(self.run+'/state.json',self.state)
        with self.assertRaisesRegex(ValueError,'rating slot directory differs'):self.export()

    def active_anchor_at_latest_rating(self):
        self.advance_run(320)
        slot=self.rating_slot(320)
        cache=self.put(self.run+'/policy-anchor/probabilities/current.json',dict(model_id='anchor'))
        self.state['ratings']=dict(slots=[slot])
        self.state['policy_anchor']=dict(active=dict(
            cache=dict(path=cache.relative_to(self.root).as_posix(),sha256=reports.checksum(cache.read_bytes())),
            fit={key:slot[key] for key in ('report','spec')}))
        self.put(self.run+'/state.json',self.state)
        return slot

    def test_latest_rating_also_used_by_anchor_deduplicates_and_incrementally_reuses(self):
        slot=self.active_anchor_at_latest_rating()
        original={key:(self.root/slot[key]['path']).read_bytes() for key in ('report','spec')}
        output,manifest=self.export(output='results/anchor-first')
        for key,raw in original.items():
            name=Path(slot[key]['path']).relative_to(self.run).as_posix()
            self.assertEqual((output/name).read_bytes(),raw)
            self.assertEqual(sum(e['path']==name for e in manifest['files']),1)
        completed=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/reports/export-training-reports.py'),
            '--root',str(self.root),'--run',self.run,'--output','results/anchor-continued','--continue','--no-push'],
            capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stderr)
        continued=self.root/'results/anchor-continued'
        manifest=json.loads((continued/'export-manifest.json').read_text())
        self.assertEqual(manifest['rating_slot_generation'],320)
        for key,raw in original.items():
            name=Path(slot[key]['path']).relative_to(self.run).as_posix()
            self.assertFalse((continued/name).exists())
            reused=[e for e in manifest['reused_files'] if e['path']==name]
            self.assertEqual(len(reused),1)
            self.assertEqual(reused[0]['previous_export'],'results/anchor-first')
            self.assertEqual((self.root/reused[0]['previous_export']/name).read_bytes(),raw)
            self.assertEqual((self.root/slot[key]['path']).read_bytes(),raw)

    def test_duplicate_anchor_rating_with_changed_bytes_still_aborts_publication(self):
        slot=self.active_anchor_at_latest_rating();target=self.root/slot['report']['path']
        original=target.read_bytes();changed=original.replace(b'320',b'321')
        self.assertNotEqual(original,changed);self.assertEqual(len(original),len(changed))
        original_files=reports.report_files
        def change_between_selections(root,directory,**kwargs):
            for path in original_files(root,directory,**kwargs):
                if path==target:target.write_bytes(changed)
                yield path
        with patch.object(reports,'report_files',side_effect=change_between_selections):
            with self.assertRaisesRegex(ValueError,'Conflicting export destination: ratings/slots/generation-000320/report.json'):
                self.export(output='results/anchor-changed')
        self.assertFalse((self.root/'results/anchor-changed').exists())

    def test_only_latest_committed_rating_slot_is_copied(self):
        old=self.rating_slot(10);latest=self.rating_slot(50)
        self.rating_slot(60)  # On disk but not yet committed in rating state.
        self.state['ratings']=dict(slots=[latest,old])
        self.put(self.run+'/state.json',self.state)
        self.put(self.run+'/ratings/slots/generation-000010/report.json',b'old evidence not selected')
        output,manifest=self.export()
        self.assertEqual(manifest['rating_slot_generation'],50)
        self.assertEqual([p.name for p in (output/'ratings/slots').iterdir()],['generation-000050'])
        self.assertEqual(len(list((output/'ratings/slots/generation-000050').iterdir())),5)
        path=self.root/latest['records']['path'];path.write_bytes(b'{"changed":true}\n')
        with self.assertRaisesRegex(ValueError,'evidence changed'):
            self.export()

    def test_uncommitted_rating_directory_without_state_slot_is_excluded(self):
        self.rating_slot(60)
        output,manifest=self.export()
        self.assertIsNone(manifest['rating_slot_generation'])
        self.assertFalse((output/'ratings/slots').exists())

    def test_retired_panel_trigger_slot_exported_until_archived(self):
        old=self.rating_slot(10);latest=self.rating_slot(50);self.rating_slot(60)
        self.state['ratings']=dict(slots=[old,latest],panel_gates=dict(retired={
            'v4-panel':dict(generation=10),'il-panel':dict(generation=10)}))
        self.put(self.run+'/state.json',self.state)
        output,manifest=self.export()
        self.assertEqual(manifest['rating_slot_generation'],50)
        self.assertEqual({p.name for p in (output/'ratings/slots').iterdir()},
                         {'generation-000010','generation-000050'})
        for key in ('panels','spec','records'):
            path=self.root/old[key]['path']
            self.assertEqual((output/path.relative_to(self.root/self.run)).read_bytes(),path.read_bytes())

    def test_continue_reuses_legacy_exports_but_copies_new_and_changed_reports(self):
        original,_=self.export(output='results/original')
        manifest_path=original/'export-manifest.json'
        legacy=json.loads(manifest_path.read_text());legacy['format']='selfplay-report-export/1.0.0'
        manifest_path.write_bytes(reports.encode(legacy))
        self.advance_run(61)
        output,manifest=self.export(output='results/next',continue_export=True)
        self.assertTrue(manifest['incremental'])
        self.assertFalse((output/'iteration-0059/report.json').exists())
        self.assertTrue((output/'iteration-0060/report.json').exists())
        self.assertTrue((output/'state.json').exists())
        reused=next(e for e in manifest['reused_files'] if e['path']=='iteration-0059/report.json')
        self.assertEqual(reused['previous_export'],'results/original')
        for entry in manifest['reused_files']:
            path=self.root/entry['previous_export']/entry['previous_path']
            self.assertEqual(reports.checksum(path.read_bytes()),entry['sha256'])
        changed=dict(iteration=59,timings=dict(iteration_seconds=2),finalized=True)
        self.put(self.run+'/iteration-0059/report.json',changed)
        output,manifest=self.export(output='results/finalized',continue_export=True)
        self.assertEqual(json.loads((output/'iteration-0059/report.json').read_text()),changed)
        self.assertNotIn('iteration-0059/report.json',{e['path'] for e in manifest['reused_files']})

    def test_continue_first_export_and_foreign_or_future_bundles_do_not_skip_files(self):
        first,baseline=self.export(output='results/first',continue_export=True)
        self.assertEqual(baseline['reused_files'],[])
        path=first/'export-manifest.json';foreign=dict(baseline,run='artifacts/step5/another-run')
        path.write_bytes(reports.encode(foreign))
        _,manifest=self.export(output='results/foreign-check',continue_export=True)
        self.assertEqual(manifest['reused_files'],[])
        self.assertEqual(len(manifest['files']),len(baseline['files']))
        for previous in (first,self.root/'results/foreign-check'):
            path=previous/'export-manifest.json';future=dict(baseline,committed_generation=61)
            path.write_bytes(reports.encode(future))
        _,manifest=self.export(output='results/future-check',continue_export=True)
        self.assertEqual(manifest['reused_files'],[])

    def test_continue_validates_actual_old_bytes_and_keeps_references_flat(self):
        original,_=self.export(output='results/first')
        (original/'iteration-0059/report.json').write_bytes(b'corrupted old export')
        second,manifest=self.export(output='results/second',continue_export=True)
        self.assertTrue((second/'iteration-0059/report.json').exists())
        self.assertTrue(any('Previous report unavailable or changed' in w for w in manifest['warnings']))
        self.advance_run(61)
        _,manifest=self.export(output='results/third',continue_export=True)
        report=next(e for e in manifest['reused_files'] if e['path']=='iteration-0059/report.json')
        self.assertEqual(report['previous_export'],'results/second')
        history=next(e for e in manifest['reused_files'] if e['path']=='retention-history.json.gz')
        self.assertEqual(history['previous_export'],'results/first')

    def test_continue_aborts_if_reused_evidence_changes_during_publication(self):
        original,_=self.export(output='results/original')
        original_encode=reports.encode
        def concurrent_write(value):
            if value.get('format')==reports.FORMAT:
                (original/'iteration-0059/report.json').write_bytes(b'changed during export')
            return original_encode(value)
        with patch.object(reports,'encode',side_effect=concurrent_write):
            with self.assertRaisesRegex(ValueError,'Previous report changed during export'):
                self.export(output='results/incomplete',continue_export=True)
        self.assertFalse((self.root/'results/incomplete').exists())

    def test_continue_cli_reuses_unchanged_latest_rating_evidence(self):
        slot=self.rating_slot(60);self.state['ratings']=dict(slots=[slot])
        self.put(self.run+'/state.json',self.state)
        self.export(output='results/previous')
        self.advance_run(61)
        completed=subprocess.run([sys.executable,str(ROOT/'scripts/reports/export-training-reports.py'),
            '--root',str(self.root),'--run',self.run,'--output','results/continued','--continue','--no-push'],
            capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stderr)
        output=self.root/'results/continued'
        manifest=json.loads((output/'export-manifest.json').read_text())
        self.assertFalse((output/'ratings/slots').exists())
        self.assertEqual(len([e for e in manifest['reused_files'] if e['path'].startswith('ratings/slots/')]),5)
        self.assertEqual(manifest['rating_slot_generation'],60)
        self.assertIn('Reused',completed.stdout)

    def test_new_performance_documents_are_found_by_name_without_traces_or_bulk_files(self):
        base=self.run+'/iteration-0059/'
        wanted={'timing-report.json':dict(phase='collect'),'lane-startup.json':dict(contract='brass-lab-lane-startup/1.0.0'),
                'teacher-shadow/startup-breakdown.json':dict(mono=1),'perf_summary.json':dict(x=1),
                'profile-ppo/profile.json':dict(top=['op']),'profile-ppo/PROFILE.md':b'# Profile\n',
                'throughput.jsonl':b'{"t":1}\n{"t":2}\n'}
        for name,value in wanted.items():self.put(base+name,value)
        for name in ('profile-ppo/host_12.1730000.pt.trace.json','profile-ppo/events.out.tfevents.1','profile-ppo/report.json',
                     'notes.json','sample.npz','run.log'):
            self.put(base+name,b'{}' if name.endswith('.json') else b'not selected')
        self.put(self.run+'/iteration-0050/timing-report.json',dict(old=True))   # Outside the latest iterations.
        self.put(self.run+'/profile-collection/profile-summary.json',dict(batches=3))
        self.put(self.run+'/profile-collection/summary.json',dict(generic=True))
        self.put(self.run+'/profile-collection/host.pt.trace.json',b'{}')
        output,manifest=self.export()
        exported={e['path'] for e in manifest['files']}
        for name in wanted:self.assertEqual((output/'iteration-0059'/name).read_bytes(),(self.root/self.run/'iteration-0059'/name).read_bytes())
        self.assertEqual((output/'profile-collection/profile-summary.json').read_bytes(),
                         (self.root/self.run/'profile-collection/profile-summary.json').read_bytes())
        for name in ('iteration-0059/profile-ppo/host_12.1730000.pt.trace.json','iteration-0059/profile-ppo/events.out.tfevents.1',
                     'iteration-0059/profile-ppo/report.json','iteration-0059/notes.json','iteration-0059/sample.npz',
                     'iteration-0059/run.log','iteration-0050/timing-report.json','profile-collection/host.pt.trace.json',
                     'profile-collection/summary.json'):
            self.assertNotIn(name,exported);self.assertFalse((output/name).exists())
        self.assertEqual(manifest['warnings'],[])
        self.assertEqual([m for m in manifest['missing'] if 'erformance' in m['reason']],[])
        later,again=self.export(output='results/performance-again',continue_export=True)
        self.assertEqual({e['path'] for e in again['reused_files']}>=set('iteration-0059/'+n for n in wanted),True)
        self.assertFalse((later/'iteration-0059/timing-report.json').exists())

    def test_oversized_or_unreadable_performance_documents_are_reported_not_fatal(self):
        base=self.run+'/iteration-0059/'
        self.put(base+'profile-huge.json',b'{"a":"'+b'x'*200+b'"}')
        self.put(base+'timing-partial.json',b'{"half":')
        self.put(base+'timing-ok.json',dict(ok=True))
        with patch.object(reports,'PERFORMANCE_MAX_BYTES',100):
            output,manifest=self.export()
        self.assertEqual((output/'iteration-0059/timing-ok.json').read_bytes(),(self.root/self.run/'iteration-0059/timing-ok.json').read_bytes())
        for name in ('profile-huge.json','timing-partial.json'):self.assertFalse((output/'iteration-0059'/name).exists())
        self.assertIn(base+'profile-huge.json',{m['source'] for m in manifest['missing']})
        self.assertTrue(any('timing-partial.json' in w for w in manifest['warnings']))

    def vp_rows(self, generations, *, shift=0.):
        return [dict(generation=g,seat_games=896,tables=224,vp_sum=120000.+g+shift) for g in generations]

    def vp_run(self, generation, rows, *, committed=None, initial='a'*64):
        """A run whose state names an initial checkpoint, plus its cumulative VP cache and latest curve."""
        self.state.update(iteration=generation,history=[dict(generation=0,path=self.run+'/initial.pt',sha256=initial,model_id='m0')])
        slot=self.rating_slot(generation) if generation==60 else None
        self.state['ratings']=dict(slots=[slot] if slot else [])
        self.put(self.run+'/state.json',self.state)
        self.put(self.run+'/ratings/vp-history.json',reports.vp_history_bytes(dict(format='selfplay-vp-history/1.0.0',
            initial_checkpoint=dict(path=self.run+'/initial.pt',sha256=initial,model_id='m0'),
            committed_generation=generation if committed is None else committed,iterations=rows)))
        if slot:
            self.put(f'{self.run}/ratings/slots/generation-{generation:06d}/progress_vp.svg',
                     b'<svg xmlns="http://www.w3.org/2000/svg"><title>truncated</title></svg>\n')

    def earlier_vp_export(self, generation=50, rows=None, **kwargs):
        self.vp_run(generation,self.vp_rows(range(1,generation+1)) if rows is None else rows,**kwargs)
        return self.export(output=f'results/earlier-g{generation}')

    def chart(self, history, generation):
        return b'<svg xmlns="http://www.w3.org/2000/svg"><title>merged %d rows g%d</title></svg>\n'%(len(history['iterations']),generation)

    def test_vp_history_lost_in_a_restore_is_completed_from_earlier_exports_and_redrawn(self):
        earlier,_=self.earlier_vp_export()
        self.vp_run(60,self.vp_rows(range(52,61)))
        own=(self.root/self.run/'ratings/vp-history.json').read_bytes()
        curve=self.root/self.run/'ratings/slots/generation-000060/progress_vp.svg'
        before=curve.read_bytes()
        with patch.object(reports,'vp_chart_bytes',self.chart):
            output,manifest=self.export(output='results/restored')
        merged=json.loads((output/'ratings/vp-history.json').read_text())
        self.assertEqual([r['generation'] for r in merged['iterations']],list(range(1,51))+list(range(52,61)))
        self.assertEqual(merged['committed_generation'],60)
        self.assertEqual(merged['iterations'][-1],self.vp_rows([60])[0])
        self.assertEqual((output/'ratings/vp-history.json').read_bytes(),reports.vp_history_bytes(merged))
        self.assertEqual((output/'ratings/slots/generation-000060/progress_vp.svg').read_bytes(),self.chart(merged,60))
        entries={e['path']:e for e in manifest['files']}
        for name,source in (('ratings/vp-history.json',own),('ratings/slots/generation-000060/progress_vp.svg',before)):
            entry=entries[name];self.assertEqual(entry['transform'],reports.VP_MERGE)
            self.assertEqual(entry['source_sha256'],reports.checksum(source));self.assertEqual(entry['source_bytes'],len(source))
            self.assertEqual(entry['sha256'],reports.checksum((output/name).read_bytes()))
        report=manifest['vp_history_merge']
        self.assertEqual((report['added_generations'],report['added_ranges']),(50,[[1,50]]))
        self.assertEqual([s['export'] for s in report['sources']],['results/earlier-g50'])
        self.assertTrue(any('lacked 50 generations' in w for w in manifest['warnings']))
        # The run's own files, and the earlier export, are untouched.
        self.assertEqual((self.root/self.run/'ratings/vp-history.json').read_bytes(),own);self.assertEqual(curve.read_bytes(),before)
        self.assertEqual(json.loads((earlier/'ratings/vp-history.json').read_text())['committed_generation'],50)
        with patch.object(reports,'vp_chart_bytes',self.chart):
            _,again=self.export(output='results/restored-next',continue_export=True)
        self.assertEqual({'ratings/vp-history.json','ratings/slots/generation-000060/progress_vp.svg'}<=
                         {e['path'] for e in again['reused_files']},True)

    def test_vp_history_keeps_exact_totals_but_redraws_the_exported_chart(self):
        self.earlier_vp_export()
        for name, rows, earlier in (('intact', self.vp_rows(range(1, 61)), None), ('other_lineage', self.vp_rows(range(52, 61)), 'b' * 64)):
            with self.subTest(name):
                if earlier:
                    shutil.rmtree(self.root / 'results/case-intact')
                    shutil.rmtree(self.root / 'results/earlier-g50')
                    self.earlier_vp_export(initial=earlier)
                self.vp_run(60, rows)
                source_chart=self.root/self.run/'ratings/slots/generation-000060/progress_vp.svg'
                source_bytes=source_chart.read_bytes()
                with patch.object(reports, 'vp_chart_bytes', self.chart):
                    output, manifest = self.export(output='results/case-' + name)
                self.assertIsNone(manifest['vp_history_merge'])
                self.assertEqual((output / 'ratings/vp-history.json').read_bytes(), (self.root / self.run / 'ratings/vp-history.json').read_bytes())
                self.assertNotIn('transform', next(e for e in manifest['files'] if e['path'] == 'ratings/vp-history.json'))
                history=reports.load_json(output/'ratings/vp-history.json')
                self.assertEqual((output / 'ratings/slots/generation-000060/progress_vp.svg').read_bytes(),self.chart(history,60))
                chart=next(e for e in manifest['files'] if e['path'].endswith('progress_vp.svg'))
                self.assertEqual(chart['transform'],reports.VP_RENDER)
                self.assertEqual(chart['source_sha256'],reports.checksum(source_bytes))
                self.assertEqual(source_chart.read_bytes(),source_bytes)

    def test_overlapping_earlier_rows_that_disagree_are_skipped_whole(self):
        self.earlier_vp_export(rows=self.vp_rows(range(1,51))+self.vp_rows([52],shift=5.),generation=52)
        self.vp_run(60,self.vp_rows(range(52,61)))
        own=(self.root/self.run/'ratings/vp-history.json').read_bytes()
        with patch.object(reports,'vp_chart_bytes',self.chart):
            output,manifest=self.export(output='results/conflict')
        self.assertIsNone(manifest['vp_history_merge'])
        self.assertEqual((output/'ratings/vp-history.json').read_bytes(),own)
        self.assertTrue(any('Conflicting self-play VP evidence' in w for w in manifest['warnings']))

    def test_vp_history_repair_failures_fall_back_to_the_run_files(self):
        self.earlier_vp_export();self.vp_run(60,self.vp_rows(range(52,61)))
        own=(self.root/self.run/'ratings/vp-history.json').read_bytes()
        with patch.object(reports,'vp_chart_bytes',side_effect=ImportError('No module named matplotlib')):
            output,manifest=self.export(output='results/no-plot')
        self.assertEqual((output/'ratings/vp-history.json').read_bytes(),own)
        self.assertIsNone(manifest['vp_history_merge'])
        self.assertTrue(any('not rebuilt' in w and 'matplotlib' in w for w in manifest['warnings']))

    def test_run_vp_cache_changing_during_a_derived_export_aborts_publication(self):
        self.earlier_vp_export();self.vp_run(60,self.vp_rows(range(52,61)))
        cache=self.root/self.run/'ratings/vp-history.json'
        def chart(history,generation):
            cache.write_bytes(cache.read_bytes()+b' ');return self.chart(history,generation)
        with patch.object(reports,'vp_chart_bytes',chart),self.assertRaisesRegex(ValueError,'Report changed during export'):
            self.export(output='results/racing')
        self.assertFalse((self.root/'results/racing').exists())

    def test_vp_history_without_a_matching_state_checkpoint_is_not_touched(self):
        self.put(self.run+'/ratings/vp-history.json',dict(format='selfplay-vp-history/1.0.0',committed_generation=60,iterations=[]))
        output,manifest=self.export()
        self.assertIsNone(manifest['vp_history_merge']);self.assertEqual(manifest['warnings'],[])

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'),'Needs matplotlib to draw the chart')
    def test_redrawn_vp_curve_is_a_real_chart_of_the_completed_history(self):
        self.earlier_vp_export(generation=50,rows=self.vp_rows(range(1,51)));self.vp_run(60,self.vp_rows(range(52,61)))
        output,manifest=self.export(output='results/drawn')
        svg=(output/'ratings/slots/generation-000060/progress_vp.svg').read_text(encoding='utf-8')
        import xml.etree.ElementTree as ET
        ET.fromstring(svg)
        self.assertIn('self-play learner VP',svg);self.assertIn('5 complete groups / 50 iterations',svg)
        self.assertIn('1 groups missing evidence',svg)

    @unittest.skipUnless((ROOT / 'results/selfplay-joint/state.json').is_file(),
                         'Optional archived iteration-60 reports are not installed')
    def test_real_iteration60_exports_can_be_bundled_without_models_or_torch(self):
        # Reconstruct only report paths in a temporary fixture, never the real run.
        source = ROOT / 'results/selfplay-joint'
        state = json.loads((source / 'state.json').read_text())
        self.run = 'artifacts/step5/v4-selfplay-joint'
        for filename in ('state.json', 'retention-history.json'):
            self.put(self.run + '/' + filename, (source / filename).read_bytes())
        self.put(self.run + '/iteration-0059/report.json', (source / 'iter59.json').read_bytes())
        self.put(state['evaluations'][-1]['report'], (source / 'monitor.json').read_bytes())
        self.put(state['champion_gate']['recent'][-1]['report'], (source / 'champion.json').read_bytes())
        output, manifest = self.export(output='results/real-evidence-smoke')
        self.assertEqual(manifest['committed_generation'], 60)
        self.assertEqual(len(manifest['files']), 5)
        self.assertEqual((output / 'iteration-0059/report.json').read_bytes(), (source / 'iter59.json').read_bytes())
        self.assertIn(self.run + '/iteration-0058/report.json', {m['source'] for m in manifest['missing']})


if __name__ == '__main__':
    unittest.main()
