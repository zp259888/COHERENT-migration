"""CPU-only Z1 inspection tests with the installed chain fixture and mock motors."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_t1_apple_approach import Harness, Z1Plant
from t4_camera import (APERTURE, CAMERA_PREFIX, FOCAL, HEIGHT, MOUNTS, WIDTH,
                       WRIST_OFFSET, _mount_pose, _usd_quaternion)
from t4_dog_observe import ObserveMotion


def plant():
    a = Z1Plant()
    a.name = 'aliengo_0'
    a.prim_path = '/World/' + a.name
    a.q = a.model.pregrasp(a.q, np.array([.41, .03, .18]),
                           Rotation.from_euler('y', 85., degrees=True))
    a.q_cmd = a.q.copy()
    a.update_pose()
    a.gripper.position = a.gripper.target = -.65
    a.joint_arm_indices = np.arange(12, 18)
    a.velocities = np.zeros(19)
    a.get_joint_velocities = lambda: a.velocities
    paths = tuple(a.prim_path + '/' + link for link in ('gripperStator', 'gripperMover'))
    a.touch = set(paths)
    sensor = SimpleNamespace(get_rigid_body_raw_data=lambda p: [object()] if p in a.touch else [])
    a._t4_finger_binding = (paths, sensor)
    return Harness(agent=a, name=a.name)


def geometry(a):
    mount = WRIST_OFFSET if os.getenv('COHERENT_T4_WRIST_MOUNT') == 'offset' else MOUNTS[a.name]
    lens, camera = _mount_pose(a.name, a.position, a.orientation, mount)
    return dict(source='DepthLinear', camera_id=CAMERA_PREFIX+a.name, frame_id=31,
                depth_m=np.full((HEIGHT, WIDTH), .55, np.float32), position_m=lens,
                usd_wxyz=_usd_quaternion(camera), focal_px=WIDTH*FOCAL/APERTURE)


def run(motion, a):
    for _ in range(81):
        result = motion.tick()
        json.dumps(result, allow_nan=False)
        if result['status'] != 'running':
            return result
        a.step()
    raise AssertionError('motion exceeded step budget')


class DogObserveTests(TestCase):
    def setUp(self):
        self.h = plant()
        self.a = self.h.agent
        self.g = geometry(self.a)
        self.motion = ObserveMotion(self.h, geometry=self.g)

    def test_self_only_lift_both_mounts(self):
        for profile in ('original', 'offset'):
            with self.subTest(profile=profile), patch.dict(os.environ, COHERENT_T4_WRIST_MOUNT=profile):
                h = plant()
                a = h.agent
                # No simulated object data available on the motion path.
                del a.object_position, a.attached_prim_list
                a.velocities[:12] = 8.
                a.base += [-1.2, .3, .15]
                a.update_pose()
                start, joints = a.position.copy(), a.q.copy()
                motion = ObserveMotion(h, a.name, 'inspect', geometry(a))
                result = run(motion, a)
                self.assertEqual(result['status'], 'ready', result)
                self.assertEqual(result['stable_steps'], 3)
                self.assertLessEqual(result['steps'], 80)
                self.assertGreaterEqual(a.position[2]-start[2], .020)
                self.assertLessEqual(np.linalg.norm(a.position-start), .055)
                self.assertAlmostEqual(result['travel_m'], np.linalg.norm(a.position-start))
                self.assertEqual(result, motion.tick())
                self.assertEqual(h.holds, [a.name])
                self.assertEqual(a.gripper.target, -.65)
                q = np.vstack([joints]+a.commands)
                self.assertLessEqual(np.max(np.abs(np.diff(q, axis=0))), .012001)
                self.assertTrue(np.all(q >= a.model.bounds[0]) and np.all(q <= a.model.bounds[1]))

    def assert_rejected(self, reason):
        result = self.motion.tick()
        self.assertEqual((result['status'], result['reason']), ('blocked', reason), result)
        self.assertEqual(self.motion.tick(), result)
        self.assertFalse(self.a.commands)

    def test_wrong_camera(self):
        self.g['camera_id'] = CAMERA_PREFIX+'franka_0'
        self.assert_rejected('invalid_observation_camera')

    def test_lateral_hint_stays_within_lift_corridor(self):
        def candidate(g,up,stroke,context):
            self.assertIsNotNone(context)
            return [up*stroke+[0.,.004,0.],up*stroke]
        with patch('t4_inspection.inspection_moves',side_effect=candidate):
            motion=ObserveMotion(self.h,geometry=self.g,context=(None,None))
            outcome=run(motion,self.a)
        self.assertEqual(outcome['status'],'ready',outcome)
        self.assertEqual(outcome['candidate_count'],2)
        self.assertLessEqual(np.linalg.norm(np.subtract(outcome['tcp_m'],outcome['start_m'])[:2]),.009)

    def test_unsafe_hint_is_discarded_before_any_command(self):
        def invalid_candidate(g,up,stroke,context):
            return [up*stroke+[.05,0.,0.],up*stroke]
        with patch('t4_inspection.inspection_moves',side_effect=invalid_candidate):
            outcome=run(self.motion,self.a)
        self.assertEqual(outcome['status'],'ready',outcome)
        self.assertEqual(outcome['candidate_index'],1)

    def test_unstamped_depth(self):
        del self.g['frame_id']
        self.assert_rejected('invalid_observation_frame')

    def test_stale_pose(self):
        self.g['position_m'][0] += .01
        self.assert_rejected('stale_observation_pose')

    def test_no_usable_depth(self):
        self.g['depth_m'][:] = np.nan
        self.assert_rejected('sparse_observation_depth')

    def test_clutter_at_lens(self):
        self.g['depth_m'][230:250, 310:330] = .018
        self.assert_rejected('obstructed_observation_path')

    def test_future_grip_collision_blocks_before_first_command(self):
        # An external point beside the palm lies inside the *future* swept
        # aperture. Project through the current mount, not a fixed pixel.
        rot = Rotation.from_quat(np.roll(self.a.orientation, -1))
        cam = Rotation.from_quat(np.roll(self.g['usd_wxyz'], -1))
        world = self.a.position + rot.apply([.054, .058, .045])
        x, y, z = cam.inv().apply(world-self.g['position_m'])
        u = round((WIDTH-1)/2 - x*self.g['focal_px']/z)
        v = round((HEIGHT-1)/2 + y*self.g['focal_px']/z)
        self.g['depth_m'][v, u] = -z
        self.assert_rejected('obstructed_observation_path')

    def test_bad_joint_order(self):
        self.a.get_joint_names = lambda: self.a.model.names[::-1]
        self.assert_rejected('arm_joint_order_mismatch')

    def test_model_disagreement(self):
        self.a.position[1] += .02
        self.assert_rejected('arm_model_pose_mismatch')

    def test_overspeed(self):
        self.a.velocities[14] = -4.
        self.assert_rejected('observation_overspeed')

    def test_missing_touch(self):
        self.a._t4_finger_binding = None
        self.assert_rejected('finger_contact_unavailable')

    def test_missing_solution(self):
        with patch('t4_dog_observe.ArmModel.pregrasp', side_effect=ValueError):
            self.assert_rejected('observation_ik_unavailable')

    def test_failures_during_motion_stop_new_commands(self):
        for cause in ('lost_finger_contact', 'jaw_not_stable', 'arm_base_moved'):
            with self.subTest(cause=cause):
                h = plant()
                a = h.agent
                motion = ObserveMotion(h, geometry=geometry(a))
                self.assertEqual(motion.tick()['status'], 'running')
                a.step()
                if cause == 'lost_finger_contact':
                    a.touch.pop()
                elif cause == 'jaw_not_stable':
                    a.gripper.position -= .1
                else:
                    a.base[0] += .01
                self.assertEqual(motion.tick()['reason'], cause)
                self.assertEqual(h.holds, [a.name])
                self.assertEqual(len(a.commands), 1)

    def test_frozen_arm_cannot_pass(self):
        self.a.frozen = True
        result = run(self.motion, self.a)
        self.assertEqual(result['reason'], 'observation_motion_timeout')
        self.assertEqual((result['steps'], result['travel_m']), (80, 0.))
        self.assertEqual(self.h.holds, [self.a.name])

    def test_unsettled_arm_cannot_pass(self):
        self.a.velocities[12] = .12
        result = run(self.motion, self.a)
        self.assertEqual(result['reason'], 'observation_velocity_disagreement')
        self.assertEqual(result['status'], 'blocked')
        self.assertGreater(result['travel_m'], .02)
        self.assertEqual(result['stable_steps'], 0)
