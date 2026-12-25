"""Synthetic arm evidence and the actual standard-library-only postprocessor."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'OmniGibson'/'Benchmark'
sys.path.insert(0, str(ROOT))
from t4_health import audit_arm_health


def arm_log():
    robots = [('aliengo_0', 'link00', 'gripperStator', 'gripperStator', 'gripperMover'),
              ('franka_0', 'panda_link0', 'panda_hand', 'panda_leftfinger', 'panda_rightfinger')]
    samples, touch = [], []
    for phase, step in [('before_touch', 0), ('after_touch', 0), ('after_step', 1), ('ready', 120)]:
        for name, base, wrist, left, right in robots:
            prefix = '/World/'+name+'/'
            samples.append(dict(phase=phase, step=step, agent=name, base_path=prefix+base,
                wrist_path=prefix+wrist, source='PhysX_dynamic_control/get_rigid_body',
                measured_m=[.015, 0., 0.], fk_m=[0., 0., 0.], position_error_m=.015,
                angle_error_rad=.10, valid=True, retries=0, base_retries=0))
            if step == 120:
                touch.append(dict(agent=name, paths=[prefix+left, prefix+right],
                                  configured=True, warmed=True, generation=1))
    samples[3]['retries'] = 1
    return dict(verified=True, samples=samples, touch=touch, runtime={})


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


class ArmHostTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def check(self, data):
        write(self.root/'arm-pose-diagnostics.json', data)
        return audit_arm_health(self.root)

    def finalize(self, mode, result, expected, stage='full'):
        write(self.root/'manifest.json', dict(mode=mode, validation_version='video-t4-v3-vlm2.9', perception='vlm', t4_release='T4-VLM-v2.9',
                                              franka_mount='wrist',validation_stage=stage))
        write(self.root/'result.json', result)
        proc = subprocess.run([sys.executable, '-B', '-S', str(HERE/'finalize.py'), '--mode', mode,
            '--output', str(self.root), '--validation-stage', stage, '--exit-code', str(result['exit_code'])],
            env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True)
        report = json.loads((self.root/'result.json').read_bytes())
        self.assertEqual(report['status'], expected, (report, proc.stderr))
        self.assertEqual(proc.returncode, int(expected not in ('health_passed', 'goal_verified', 'stage_verified')),
                         proc.stderr)
        self.feedback = (self.root/'feedback.txt').read_text(encoding='utf-8')
        self.assertIn('arm_health: ', self.feedback)
        return report

    def test_complete_checkpoints_and_bounded_retries(self):
        result = self.check(arm_log())
        self.assertTrue(result['verified'], result)
        self.assertEqual((result['samples'], result['retries']), (8, 1))
        self.assertEqual(result['touch_ready'], ['aliengo_0', 'franka_0'])

    def test_verified_flag_alone_cannot_release_invalid_checks(self):
        for field, value in [('valid', 1), ('phase', 'ready'), ('agent', 'franka_0'), ('step', False),
                             ('source', 'scene'), ('wrist_path', '/World/apple'), ('base_path', ''),
                             ('position_error_m', 8.052), ('angle_error_rad', .10001),
                             ('position_error_m', float('nan')), ('angle_error_rad', -1),
                             ('fk_m', [8, 0, 0]), ('base_retries', True), ('retries', 2)]:
            with self.subTest(field=field, value=value):
                data = arm_log()
                data['samples'][2][field] = value
                self.assertFalse(self.check(data)['verified'])
        for field, value in [('paths', []), ('warmed', False), ('agent', 'aliengo_0'),
                             ('configured', 1), ('generation', 0)]:
            with self.subTest(field=field):
                data = arm_log()
                data['touch'][1][field] = value
                self.assertFalse(self.check(data)['verified'])
        data = arm_log()
        data['samples'].pop()
        self.assertFalse(self.check(data)['verified'])

    def test_health_needs_arm_evidence_even_with_a_valid_camera_stream(self):
        from t4_camera_trials import mock_health
        mock_health(json.loads((HERE/'t4_health_fixture.json').read_bytes()), 'per_render', self.root)
        result = json.loads((self.root/'result.json').read_bytes())
        result['perception'] = 'vlm'
        for name in ('aliengo_0', 'franka_0'):
            result['camera_probe']['cameras'][name]['depth_source'] = 'DepthLinear'
        write(self.root/'camera-probe.json', result['camera_probe'])
        # A v2.9 depth stream without the visibility sample is incomplete.
        report = self.finalize('health', result, 'camera_unverified')
        self.assertIn('franka_0: Missing Franka visibility probe', report['camera_health']['errors'])
        row = result['camera_probe']['cameras']['franka_0']
        row.update(visibility_frame_id=row['frame_ids'][0], source_visibility=dict(
            assessment='obstructed', foreground_fraction=.36, arm_fraction=.36, valid_fraction=1.))
        write(self.root/'camera-probe.json', result['camera_probe'])
        report = self.finalize('health', result, 'arm_unverified')
        self.assertTrue(report['camera_health']['verified'])
        self.assertIn('arm-pose-diagnostics.json', self.feedback)
        self.check(arm_log())
        self.assertTrue(self.finalize('health', result, 'health_passed')['arm_health']['verified'])

    def run_chain(self, fault='', stage='full'):
        # Reuse the direct, synthetic robot fixture only to create the journals.
        from test_t4_control import ControlTests
        case = ControlTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.root = case.root
        from t4_contract import FRANKA_MOUNTS, FRANKA_AIM
        with patch.dict(os.environ, COHERENT_T4_STAGE=stage):
            case.execute(fault)
        write(self.root/'camera-diagnostics.json', dict(
            aliengo_0=dict(camera='/World/T4_RGB_aliengo_0', mount_link='/World/aliengo_0/gripperStator'),
            quadrotor_0=dict(camera='/World/T4_RGB_quadrotor_0', mount_link='/World/quadrotor_0/basket'),
            franka_0=dict(
            camera='/World/T4_RGB_franka_0', mount_link='/World/franka_0/panda_hand',
            offset_m=list(FRANKA_MOUNTS['wrist']), aim_m=list(FRANKA_AIM))))
        self.check(arm_log())
        if case.failure:
            return dict(status='skill_failed', exit_code=1, perception='vlm',
                        failure_skill=case.failure.skill, failure_result=case.failure.result)
        return dict(status='goal_verified', exit_code=0, perception='vlm')

    def test_all_requires_arm_audit_in_its_own_run(self):
        result = self.run_chain()
        report = self.finalize('all', result, 'goal_verified')
        self.assertTrue(report['arm_health']['verified'])
        self.assertEqual(report['t4_evidence']['franka_mount'], 'wrist')
        self.assertEqual(report['t4_evidence']['version'], 'merom-apple-t4-vlm-v2.9')
        bad = arm_log()
        bad['samples'][4]['position_error_m'] = 8.052
        self.check(bad)
        report = self.finalize('all', result, 'arm_unverified')
        self.assertFalse(report['arm_health']['verified'])
        self.assertIn('after_step step 1 aliengo_0: position_error_m=8.052', self.feedback)

    def test_stage_stops_preserve_both_gates_and_cannot_pass_as_full(self):
        for stage,physical,checks in (('pick','picked',1),('handover','landed',5),('receive','received',6)):
            with self.subTest(stage=stage):
                self.assertEqual(self.run_chain(stage=stage)['exit_code'],0)
                self.assertFalse((self.root/'goal.json').exists())
                result=dict(status='stage_verified', exit_code=0, perception='vlm',
                            health_after='passed', execution_completed=False,validation_stage=stage)
                report=self.finalize('all',result,'stage_verified',stage)
                self.assertEqual(report['test_scope'],'stage_'+stage)
                self.assertEqual(report['t3_verification']['stage'], physical)
                self.assertEqual(report['t4_evidence']['visual_checks'],checks)
                self.assertEqual(report['t2_feedback']['prefix_visual_checks'],checks)
                self.assertTrue(report['t2_feedback']['plan_complete'])
                self.assertFalse(report['execution_completed'])
                self.finalize('all',dict(result,status='goal_verified'),'stage_unverified',stage)
                self.finalize('all',result,'stage_unverified')
                # Changing both public declarations cannot relabel a shorter trace.
                wrong='receive' if stage!='receive' else 'handover'
                self.finalize('all',dict(result,validation_stage=wrong),'feedback_unverified',wrong)

    def test_preserve_original_failure_and_no_temporal_request(self):
        result = self.run_chain('early_stop')
        self.check(dict(verified=False, samples=[], touch=[], error='invalid_z1_joints'))
        self.finalize('all', result, 'skill_failed')
        self.assertIn('invalid_z1_joints', self.feedback)
        self.assertIn('failure_reason: arm_model_pose_mismatch', self.feedback)
        self.assertIn('temporal_requests: 0  temporal_status: not_requested', self.feedback)

    def test_v2_evidence_can_replay_but_cannot_pass_as_v29(self):
        from t4_audit import audit, read_rows
        # Stop before the second wrist to synthesize the original v2 journal.
        with patch('t4_evidence.VERSION', 'merom-apple-t4-vlm-v2'):
            result = self.run_chain('early_stop')
        path = self.root/'evaluation/truth.jsonl'
        records = read_rows(path)
        for row in records:
            if 'wrist' in row:
                for field in ('execution_phase', 'execution_reason', 'temporal_requests'):
                    row['wrist'].pop(field)
        path.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
        self.assertTrue(audit(self.root)['verified'])
        report = self.finalize('all', result, 'skill_failed')
        self.assertIn('evidence version', report['t4_evidence']['error'])


if __name__ == '__main__':
    unittest.main()
