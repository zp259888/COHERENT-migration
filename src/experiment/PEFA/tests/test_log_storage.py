"""存储回归只模拟 API；原始文件内容、失败样本和训练特征边界均实际验证。"""

import contextlib
import gzip
import io
import json
from pathlib import Path
from unittest.mock import patch

from test_baseline import PlannerHarness, scripted_answers, main
from openai import OpenAIError
import log_storage as storage


class StorageTests(PlannerHarness):
    def packed_example(self):
        original, results, client = self.run_fake([''] + scripted_answers())
        before = {p.relative_to(original).as_posix():storage.digest_file(p) for p in original.rglob('*') if p.is_file()}
        output = Path(self.temp.name)/'compact'
        storage.pack_run(original, output)
        return original, output, results, before

    def test_lossless_pack_and_restore_and_small_indexes(self):
        original, output, results, before = self.packed_example()
        manifest = storage.verify_archive(output)
        self.assertEqual(manifest['counts'], {'episodes':1, 'decisions':6})
        self.assertEqual({p.relative_to(original).as_posix():storage.digest_file(p)
                          for p in original.rglob('*') if p.is_file()}, before)
        restored = storage.restore_run(output, Path(self.temp.name)/'restored')
        self.assertEqual({p.relative_to(restored).as_posix():storage.digest_file(p)
                          for p in restored.rglob('*') if p.is_file()}, before)
        self.assertLess(sum(p.stat().st_size for p in output.iterdir()), manifest['original_bytes'])
        rows = list(storage.iter_decisions(output))
        self.assertEqual(rows[0]['failure']['reason'], 'empty_output')
        self.assertIsNone(rows[0]['arrival_label'])
        self.assertFalse(rows[0]['confidence_training_eligible'])
        self.assertEqual(rows[-1]['executed_actions_before'], 4)
        self.assertTrue(rows[-1]['task_complete'])
        for row, event in storage.iter_evidence(output):
            self.assertEqual(row['action'], event['action'])
            self.assertEqual(row['decision_id'], event['decision_id'])
            self.assertNotIn('graph_before', row)
            self.assertNotIn('observations', row)

    def test_compact_mode_preserves_calls_and_results_then_archives_new_run(self):
        _, expected, full_client = self.run_fake(scripted_answers())
        output, actual, compact_client = self.run_fake(scripted_answers(), extra_args=['--storage_mode','compact'])
        self.assertEqual(actual, expected)
        self.assertEqual(compact_client.calls, full_client.calls)
        self.assertTrue(output.name.endswith('-compact'))
        self.assertFalse(output.with_name(output.name.removesuffix('-compact')).exists())
        self.assertEqual(storage.verify_archive(output)['counts']['decisions'], 5)
        self.assertEqual(json.loads((output/'metadata.json').read_text())['storage_mode'], 'compact')

    def test_api_failure_is_retained_in_compact_mode(self):
        error = OpenAIError('test API unavailable')
        error.status_code = 401
        output, results, _ = self.run_fake([error], extra_args=['--storage_mode','compact'])
        self.assertFalse(results[0]['success'])
        row, event = next(storage.iter_evidence(output))
        self.assertEqual(row['failure']['category'], 'api_error')
        self.assertEqual(event['execution']['status'], 'not_attempted')
        self.assertIsNone(row['arrival_label'])
        self.assertIsNone(row['subtask_acceptance_label'])

    def test_setup_error_with_no_feedback_is_retained(self):
        def setup_failure(*args):
            raise RuntimeError('mock setup failure')
        with contextlib.redirect_stdout(io.StringIO()):
            output, results = main.run_experiment(self.arguments(extra_args=['--storage_mode','compact']),
                                                  arena_factory=setup_failure)
        self.assertEqual(results[0]['termination_reason'], 'setup_or_program_error')
        self.assertEqual(storage.verify_archive(output)['counts'], {'episodes':1,'decisions':0})

    def test_exports_are_unlabelled_and_features_use_only_before_observation(self):
        _, output, _, _ = self.packed_example()
        dest = storage.export_samples(output, Path(self.temp.name)/'samples.jsonl.gz')
        with gzip.open(dest,'rt',encoding='utf-8') as handle:
            samples = [json.loads(line) for line in handle]
        originals = list(storage.iter_evidence(output))
        self.assertEqual(len(samples),6)
        for sample,(row,event) in zip(samples, originals):
            self.assertFalse(sample['targets']['confidence_training_eligible'])
            self.assertIsNone(sample['targets']['arrival_label'])
            self.assertIsNone(sample['targets']['subtask_acceptance_label'])
            self.assertNotIn('task_complete',sample['features'])
            self.assertNotIn('graph_after',sample['features'])
            self.assertNotIn('failure',sample['features'])
            if event['agent_index'] is not None:
                self.assertEqual(sample['features']['observation_before'], event['observations'][str(event['agent_index'])])
            else:
                self.assertIsNone(sample['features']['observation_before'])
        self.assertEqual(len({s['split_group'] for s in samples}),1)
        with self.assertRaises(ValueError):
            storage.export_samples(output,dest)

    def test_tampering_is_detected_before_restore(self):
        _, output, _, _ = self.packed_example()
        (output/'decisions.jsonl').write_text('tampered',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'index checksum'):
            storage.verify_archive(output)
        dest=Path(self.temp.name)/'must-not-create'
        with self.assertRaises(ValueError):
            storage.restore_run(output,dest)
        self.assertFalse(dest.exists())

    def test_bad_evidence_aborts_without_touching_source(self):
        source, results, _ = self.run_fake(scripted_answers())
        file=source/results[0]['attempt_id']/'feedback.jsonl'
        rows=[json.loads(x) for x in file.read_text().splitlines()]
        rows[0]['evidence_ref']['line']=999
        file.write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
        before=storage.digest_file(file)
        destination=Path(self.temp.name)/'bad-output'
        with self.assertRaisesRegex(ValueError,'evidence link'):
            storage.pack_run(source,destination)
        self.assertFalse(destination.exists())
        self.assertEqual(storage.digest_file(file),before)

    def test_source_change_prevents_cleanup(self):
        source, _, _ = self.run_fake(scripted_answers())
        before={p.relative_to(source).as_posix():storage.digest_file(p) for p in source.rglob('*') if p.is_file()}
        original_pack=storage.pack_run
        def pack_then_add(*args):
            result=original_pack(*args)
            (source/'new-user-file.txt').write_text('keep me',encoding='utf-8')
            return result
        with patch.object(storage,'pack_run',side_effect=pack_then_add), self.assertRaisesRegex(ValueError,'file list changed'):
            storage.compact_new_run(source)
        self.assertTrue(all(storage.digest_file(source/name)==value for name,value in before.items()))
        self.assertEqual((source/'new-user-file.txt').read_text(),'keep me')

    def test_paths_cannot_overwrite_or_escape(self):
        source, output, _, _ = self.packed_example()
        with self.assertRaises(FileExistsError):
            storage.pack_run(source,output)
        with self.assertRaises(ValueError):
            storage.pack_run(source,source/'nested')
        with self.assertRaises(ValueError):
            storage.restore_run(output,source)
        for name in ('../escape','/absolute','C:/windows','nested/../../escape',r'..\escape'):
            with self.assertRaises(ValueError):
                storage.safe_path(output,name)

    def test_partial_batch_is_not_compacted(self):
        source, _, _ = self.run_fake(scripted_answers())
        meta=source/'metadata.json'
        config=json.loads(meta.read_text()); config['repeat']=2
        meta.write_text(json.dumps(config),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Batch is incomplete'):
            storage.pack_run(source,Path(self.temp.name)/'incomplete')
        self.assertTrue(meta.exists())

    def test_physical_runs_require_a_new_label_schema(self):
        source, _, _ = self.run_fake(scripted_answers())
        meta=source/'metadata.json'
        config=json.loads(meta.read_text()); config['backend']='physical'
        meta.write_text(json.dumps(config),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'symbolic runs only'):
            storage.pack_run(source,Path(self.temp.name)/'physical')
        self.assertTrue(meta.exists())
