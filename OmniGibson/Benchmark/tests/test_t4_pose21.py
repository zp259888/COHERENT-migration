"""Regression for F7G4sy: expired gripperStator handle at the first Z1 waypoint."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_t1_physical_pose import real_agent_methods
from test_t1_apple_approach import Z1Plant
from physical_agent_pose import PoseUnavailable, read_body_pose
from z1_joint_approach import JointApproach


DOG = '/World/aliengo_0'
WRIST = DOG + '/gripperStator'
ORIGIN = ([0., 0., 0.], [0., 0., 0., 1.])


class PathReadTests(unittest.TestCase):
    def setUp(self):
        self.agent = real_agent_methods()
        self.dc = self.agent._dc_interface
        self.agent.get_ee_fk_position_orientation = Mock(side_effect=AssertionError('No FK fallback'))
        self.dc.find_articulation_body = Mock(side_effect=AssertionError('No articulation lookup'))
        self.lookups = []
        self.handles = [3]

        def lookup(path):
            self.lookups.append(path)
            if path == WRIST:
                return self.handles.pop(0)
            if path == DOG+'/link00':
                return 2
            raise AssertionError('Unexpected object path ' + path)
        self.dc.get_rigid_body = lookup

    def test_handle_is_resolved_for_every_read(self):
        self.handles = [3, 4]
        self.dc.poses[4] = ([2., 7.8, .46], [0., 0., 1., 0.])
        p, _ = self.agent.get_ee_position_orientation()
        np.testing.assert_allclose(p, self.dc.poses[3][0])
        p, q = self.agent.get_ee_position_orientation()
        np.testing.assert_allclose(p, self.dc.poses[4][0])
        np.testing.assert_allclose(q, [0., 0., 0., 1.])
        self.assertEqual(self.lookups, [WRIST]*2)
        self.assertEqual(self.agent.arm_pose_diagnostics['gripperStator']['total_retries'], 0)

    def test_requery_returns_only_the_live_measurement_and_keeps_audit(self):
        self.handles = [3, 4, 4]
        self.dc.poses[3] = ORIGIN
        self.dc.poses[4] = ([2.02, 7.82, .62], [0., 0., 0., 1.])
        p, _ = self.agent.get_ee_position_orientation()
        np.testing.assert_allclose(p, self.dc.poses[4][0])
        self.assertEqual(self.lookups, [WRIST, DOG+'/link00', WRIST])
        record = self.agent.arm_pose_diagnostics['gripperStator']
        self.assertTrue(record['valid'])
        self.assertEqual(record['retries'], 1)
        self.assertEqual(record['attempts'][0]['reason'], 'unreachable_origin')
        self.assertTrue(record['attempts'][1]['valid'])
        self.agent.get_ee_position_orientation()
        record = self.agent.arm_pose_diagnostics['gripperStator']
        self.assertEqual(record['total_retries'], 1)
        self.assertEqual(record['retries'], 0)
        self.assertEqual(record['last_issue']['reason'], 'unreachable_origin')
        json.dumps(record, allow_nan=False)

    def test_repeated_zero_no_fallback_and_one_retry(self):
        self.handles = [3, 3]
        self.dc.poses[3] = ORIGIN
        with self.assertRaisesRegex(PoseUnavailable, 'wrist_pose_unavailable') as exc:
            self.agent.get_ee_position_orientation()
        self.assertEqual(self.lookups.count(WRIST), 2)
        self.assertFalse(exc.exception.diagnostic['valid'])
        self.assertEqual(exc.exception.diagnostic['total_retries'], 1)
        self.assertEqual(exc.exception.reason, 'wrist_pose_unavailable')
        self.assertEqual(self.dc.writes, [])

    def test_origin_remains_valid_for_reachable_body(self):
        self.dc.poses[2] = ([.2, .0, .15], [0., 0., 0., 1.])
        self.dc.poses[3] = ORIGIN
        np.testing.assert_equal(read_body_pose(self.dc, 3, 0)[0], np.zeros(3))
        np.testing.assert_equal(self.agent.get_ee_position_orientation()[0], np.zeros(3))
        self.assertEqual(self.lookups.count(WRIST), 1)

    def test_stale_handle_and_bad_samples_do_not_reach_control(self):
        self.handles = [0, 3, 3, 3]
        self.dc.poses[3] = ([np.nan, 0., 0.], [0., 0., 0., 1.])
        with self.assertRaises(PoseUnavailable) as exc:
            self.agent.get_ee_position_orientation()
        json.dumps(exc.exception.diagnostic, allow_nan=False)
        self.assertEqual([r['reason'] for r in exc.exception.diagnostic['attempts']],
                         ['body_lookup_failed', 'invalid_body_pose'])
        self.dc.poses[3] = ([1., 0., 0.], [0., 0., 0., 0.])
        with self.assertRaises(PoseUnavailable):
            self.agent.get_ee_position_orientation()
        self.assertEqual(self.lookups, [WRIST]*4)

    def test_unreachable_base_is_classified_separately(self):
        self.dc.poses[2] = ORIGIN
        with self.assertRaisesRegex(PoseUnavailable, 'arm_base_pose_unavailable'):
            self.agent.get_arm_base_position_orientation()
        self.assertEqual(self.lookups, [DOG+'/link00']*2)

    def test_link_query_cannot_escape_own_robot(self):
        for invalid in ('../other', '/World/other', 'link00/../other', 'apple_agveuv_0', 'panda_hand'):
            with self.assertRaises(ValueError):
                self.agent._physics_link_pose(invalid)
        self.agent.prim_path = '/World/apple_agveuv_0'
        with self.assertRaises(ValueError):
            self.agent.get_ee_position_orientation()
        self.assertEqual(self.lookups, [])


class FirstWaypointTests(unittest.TestCase):
    def setUp(self):
        self.plant = Z1Plant()
        self.plant.base = np.array([3.146250009536743, 7.3694000244140625, .46000003814697266])
        self.plant.q[:] = [-4.0241968e-8, 1.2785166e-5, -4.751013e-6,
                           -2.275682e-6, 1.353115e-8, -4.652341e-7]
        self.base, self.q0 = self.plant.get_arm_base_position_orientation()
        self.plan = JointApproach(
            self.plant, self.base, self.q0, np.array([3.548358334, 7.419668536, .628788524]),
            [2**-.5, 0., 2**-.5, 0.], .421477326,
            [[.1373112, .00002522, -.02047317], [.04969029, 0., .09158219]])
        self.plant.q[:] = [.001258990727365017, .02191093936562538, -.01600799523293972,
                           .009778892621397972, -1.2022655937471427e-07, .0011499825632199645]
        self.plant.update_pose()

    def test_f7g4sy_identity_pose_diagnosis(self):
        done, ok, info = self.plan.step(self.base, self.q0, np.zeros(3), self.q0)
        self.assertTrue(done and not ok)
        self.assertEqual(info['reason'], 'wrist_pose_unavailable')
        self.assertAlmostEqual(info['fk_error_m'], 8.052431521720345, places=6)
        self.assertAlmostEqual(info['fk_error_rad'], .01577353646009117, places=6)
        self.assertEqual(self.plant.commands, [])

    def test_true_mismatch_still_stops_without_relaxing_limits(self):
        from scipy.spatial.transform import Rotation
        unstable = Rotation.from_euler('x', .11) * Rotation.from_quat(
            self.plant.orientation[[1,2,3,0]])
        for wrist, attitude in (
                (self.plant.position+[.0151,0.,0.], self.plant.orientation),
                (self.plant.position, unstable.as_quat()[[3,0,1,2]])):
            done, ok, info = self.plan.step(self.base, self.q0, wrist, attitude)
            self.assertTrue(done and not ok)
            self.assertEqual(info['reason'], 'arm_model_pose_mismatch')
            self.assertEqual(self.plant.commands, [])

    def test_nonfinite_measurement_always_blocks_joint_commands(self):
        done, ok, info = self.plan.step(self.base, self.q0, [np.nan, 0., 0.], self.q0)
        self.assertTrue(done and not ok)
        self.assertEqual(info['reason'], 'wrist_pose_unavailable')
        self.assertEqual(self.plant.commands, [])

    def test_remeasured_wrist_allows_a_single_command(self):
        # A small measurable offset survives. No FK value replaces it.
        measured = self.plant.position + [.001, 0., 0.]
        done, ok, info = self.plan.step(self.base, self.q0, measured, self.plant.orientation)
        self.assertFalse(done or ok)
        self.assertEqual(info['measured_wrist_m'], measured.tolist())
        self.assertAlmostEqual(info['fk_error_m'], .001)
        self.assertEqual(len(self.plant.commands), 1)
