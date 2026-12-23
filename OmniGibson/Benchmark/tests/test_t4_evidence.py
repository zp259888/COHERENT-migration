"""Exercise the deployed feedback boundary with T2 messages, camera jitter and corruption."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feedback_protocol import FeedbackGate, feedback_item, frame, ready
from t4_audit import audit, read_rows
from t4_contract import PICKS, FLIGHT, labels, PhysicsAdvanced
from t4_evidence import Evidence
from t2_loopback import connect, Harness, pick, ExecutionRunner

DOG = 'aliengo_0'


class Camera:
    def __init__(self):
        self.tick = 0
        self.frozen = set()

    def capture(self, name):
        self.tick += 1
        data = np.full((48, 64, 3), self.tick*8, dtype=np.uint8)
        data[2, 3, :] = [8, 20, 255]
        return dict(rgb=data, camera_id='lens_'+name,
                    frame_id=0 if self.tick in self.frozen else self.tick)


def response(visual):
    return dict(visual=visual, reason='probe')


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.rows = []
        self.gate = FeedbackGate('Merom_1_int_Task1', self.rows.append)
        self.gate.receive(ready(self.gate.task))
        self.camera = Camera()
        self.predict = Mock(return_value=response('succeeded'))
        self.joints = [-.73]
        self.ev = Evidence(self.root, self.camera,
                           lambda _: dict(contacts=['PRIVATE/contact'], xyz=[1, 2, 3]),
                           lambda _: self.joints, self.predict)

    def one(self, status='succeeded', used=7, finish=True, retry=False):
        actions = {DOG: [PICKS[0], dict(attached_prim_path='/World/PRIVATE')]}
        head = self.gate.dispatch(actions, '3')
        self.ev.begin(head, DOG, PICKS[0], self.ev.step)
        if retry:
            self.ev.verifier_retry(self.ev.step+2)
        t = self.ev.step + used
        info = dict(phase='close', reason='PRIVATE/reason', status=status,
                    task_steps_used=t, skill_steps_used=used, skill_budget=100, task_budget=200,
                    budget_remaining=200-t, evidence=dict(answer='PRIVATE'),
                    execution_started=bool(used), verification=dict(apple_xyz='PRIVATE'))
        item = feedback_item(DOG, self.gate.current['expected'][DOG], info, 'terminal')
        result = self.ev.end(item)
        self.gate.receive(frame(head, 'result', {DOG:item}))
        if finish and status == 'succeeded':
            self.gate.finish_plan()
        return result

    def test_private_truth_and_terminal_do_not_reach_model(self):
        def spy(packet, images):
            self.assertNotIn('PRIVATE', json.dumps(packet))
            packet.clear()
            images[0].fill(0)
            return response('succeeded')
        self.ev.model = spy
        self.one('failed')
        packet, = read_rows(self.root/'planner/inputs.jsonl')
        self.assertNotIn('PRIVATE', json.dumps(packet))
        self.assertNotIn('status', packet)
        self.assertNotIn('fault', json.dumps(packet))
        truth, = read_rows(self.root/'evaluation/truth.jsonl')
        self.assertIn('PRIVATE', json.dumps(truth))
        self.assertEqual(truth['keyframes']['fault'], packet['images'][1])
        report = audit(self.root, self.rows)
        self.assertEqual(report['confusion']['skill_outcome']['failed']['succeeded'], 1)
        self.assertTrue(report['verified'])
        self.assertTrue(self.gate.halted)

    def test_stalled_frame_counter_and_pixels_changed(self):
        self.camera.frozen = {2, 3}
        decision = self.one()
        self.predict.assert_not_called()
        self.assertEqual(decision['state'], 'unknown')
        self.assertFalse(audit(self.root, self.rows)['verified'])

    def test_before_must_not_be_repaired_using_after(self):
        self.camera.frozen = {1, 2}
        # First zero is a valid frame, so force an earlier higher watermark.
        self.ev.last_frame['lens_'+DOG] = 1
        self.one()
        self.predict.assert_not_called()
        self.assertEqual(audit(self.root, self.rows)['missing_frames'], 1)
        self.assertFalse((self.root/'planner/rgb/0001-before.png').exists())

    def test_physics_change_fatal_not_a_retry(self):
        self.camera.capture = Mock(side_effect=PhysicsAdvanced())
        with self.assertRaises(PhysicsAdvanced):
            self.one()
        self.assertEqual(self.camera.capture.call_count, 1)

    def test_gripper_conflict_uses_fresh_frame_without_advancing(self):
        self.joints = [-math.pi/2]
        self.predict.side_effect = [response('succeeded'), response('failed')]
        result = self.one()
        self.assertEqual(result['state'], 'failed')
        self.assertEqual([a['conflict'] for a in result['attempts']], [True, False])
        report = audit(self.root, self.rows)
        self.assertEqual((report['conflicts'], report['frames'], report['task_steps']), (1, 3, 7))
        self.assertTrue(self.gate.complete)  # independent control outcome

    def test_persistent_conflict_unknown(self):
        self.joints = [-math.pi/2]
        self.assertEqual(self.one()['state'], 'unknown')
        self.assertEqual(self.predict.call_count, 2)
        self.assertEqual(audit(self.root, self.rows)['reobservations'], 1)

    def test_hidden_retry_does_not_reach_predictor(self):
        self.one(retry=True)
        self.assertEqual(len(self.predict.call_args[0][1]), 2)
        self.assertNotIn('retry', json.dumps(self.predict.call_args[0][0]))
        self.assertEqual(audit(self.root, self.rows)['observation_restored'], 1)

    def test_corrupt_or_misordered_images_are_rejected(self):
        self.one(finish=False)
        self.one()
        path = self.root/'planner/rgb/0001-after.png'
        path.write_bytes((self.root/'planner/rgb/0002-before.png').read_bytes())
        with self.assertRaises(ValueError):
            audit(self.root, self.rows)

    def test_injected_fields_and_cross_episode_truth_rejected(self):
        self.one()
        for path, field, value in [('planner/inputs.jsonl', 'evidence', dict(hidden=True)),
                                   ('evaluation/truth.jsonl', 'episode_id', 'another'),
                                   ('model/decisions.jsonl', 'state', 'failed')]:
            file = self.root/path
            original = file.read_bytes()
            row, = read_rows(file)
            row[field] = value
            file.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                audit(self.root, self.rows)
            file.write_bytes(original)

    def test_verifier_and_camera_error_separate(self):
        self.ev.truth = Mock(side_effect=RuntimeError('No rigid body'))
        self.one()
        report = audit(self.root, self.rows)
        self.assertEqual(report['missing_truth'], 2)
        self.assertFalse(report['verified'])

    def test_bad_model_cannot_certify_success(self):
        self.predict.return_value = dict(visual=True, reason='invalid')
        self.assertEqual(self.one()['state'], 'unknown')
        self.assertFalse(audit(self.root, self.rows)['verified'])

    def test_zero_step_budget_does_not_produce_failure_label(self):
        self.one('timeout', used=0)
        self.predict.assert_not_called()
        self.assertEqual(audit(self.root, self.rows)['confusion']['skill_outcome']
                         ['not_evaluated']['unknown'], 1)

    def test_no_success_from_stale_pre_failure_payload_sample(self):
        item = dict(skill=FLIGHT[0], status='failed', steps_used=2,
                    info=dict(verification=dict(basket=dict(inside=True), max_payload_drift_m=.01,
                                                measured_holder='quadrotor_0', payload_samples=3)))
        self.assertEqual(labels(item)['payload_retention'], 'unknown')

    def test_recovery_link_is_private_and_cannot_target_success(self):
        self.one('failed')
        old = self.gate.current['command_id']
        head = dict(self.gate.session, command_id='repair', subtask_id='3')
        with self.assertRaises(ValueError):
            self.ev.begin(head, DOG, PICKS[0], 7, recovery_for='stale')
        self.ev.begin(head, DOG, PICKS[0], 7, recovery_for=old)
        # T5 will own recovery dispatch. This test exercises the camera interface only.
        self.ev.end(dict(event='terminal', skill=PICKS[0], agent_or_group=DOG,
                         status='succeeded', info={}, steps_used=2, sim_step=9))
        latest = read_rows(self.root/'evaluation/truth.jsonl')[-1]
        self.assertEqual(latest['recovery_for'], old)
        self.assertEqual(latest['keyframes']['recovery_end']['sim_step'], 9)
        self.assertNotIn(old, json.dumps(read_rows(self.root/'planner/inputs.jsonl')[-1]))
        with self.assertRaises(ValueError):
            self.ev.begin(dict(head, command_id='new'), DOG, PICKS[0], 9, recovery_for='repair')

    def test_real_loopback_failure_cannot_be_released_by_visual_success(self):
        self.joints = [.034, .034]
        h = Harness()
        h.agent.contact = False
        runner = ExecutionRunner(h, h.agent.step, evidence=self.ev)
        trace = self.root/'feedback-t2.jsonl'
        with connect(trace, [pick(), pick()]) as link:
            link.read()
            link.execute(runner)
            self.assertTrue(link.scheduler.gate.halted)
            self.assertFalse(link.scheduler.sent)
        self.assertEqual(audit(self.root)['fault_commands'], 1)


if __name__ == '__main__':
    unittest.main()
