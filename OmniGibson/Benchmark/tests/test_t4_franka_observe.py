"""Wrist view planning under a separate physics clock; no scene truth."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t4_franka_observe import MAX_STEPS, ObserveMotion, STABLE_STEPS
from t4_camera import _mount_pose, _usd_quaternion
from t4_view_memory import summarize, valid_summary, novel_view


class Arm:
    name = 'franka_0'
    prim_path = '/World/franka_0'
    arm_joint_names = ['panda_joint' + str(n) for n in range(1, 8)]

    def __init__(self):
        self.base = np.array([1.5, -.82, .42])
        self.tcp = self.base + [.31, .041, .266]
        self.quat = np.array([.11643241, .05585826, -.98578238, .10750093])
        self.start = np.array([0., -.4, 0., -2., 0., 1.5, .5])
        self.joints = self.start.copy()
        self.velocity = np.zeros(7)
        self.sent = []
        self.fingers = np.array([.03863, .03908])
        self.gripper = NS(get_joint_positions=lambda: self.fingers.copy())
        self.sensor = Mock()
        self.sensor.get_rigid_body_raw_data.return_value = []
        paths = tuple(self.prim_path + '/panda_' + side + 'finger' for side in ('left', 'right'))
        self._t4_finger_binding = (paths, self.sensor)
        self._ik_solver = self
        self.sparse = True
        self.attachment_attempts = 0

    @property
    def attached_prim_list(self):
        raise AssertionError('no holder state')

    @property
    def _t1_carry_joint(self):
        raise AssertionError('no constraint state')

    def frame(self, z=.60):
        pos, quat = self.get_ee_position_orientation()
        rot = Rotation.from_quat(np.roll(quat,-1))*Rotation.from_euler('z', np.pi)
        hand = pos - rot.apply([0.,0.,.100])
        q = np.roll(rot.as_quat(),1)
        p, qq = _mount_pose(self.name, hand, q)
        return dict(hand_m=hand.tolist(), hand_wxyz=q.tolist(), tcp_m=pos.tolist(),
                    jaw_m=self.fingers.tolist(), position_m=p.tolist(),
                    usd_wxyz=_usd_quaternion(qq).tolist(), source='DepthLinear',
                    depth_m=np.full((96,128), z, dtype=np.float32), focal_px=76.8)

    def is_gripper_fully_opened(self):
        return bool(np.all(np.abs(self.fingers-.04) <= .0015))

    def get_arm_base_position_orientation(self):
        return self.base.copy(), np.array([1., 0., 0., 0.])

    def get_kinematics_solver(self):
        return self

    def set_robot_base_pose(self, position, orientation):
        np.testing.assert_allclose(position, self.base)

    def get_joint_names(self):
        return list(self.arm_joint_names)

    def get_joint_positions(self):
        return np.r_[self.joints, self.fingers]

    def get_joint_velocities(self):
        return np.r_[self.velocity, 0., 0.]

    def get_ee_position_orientation(self):
        return self.tcp + .25*(self.joints-self.start)[:3], self.quat.copy()

    def get_ee_fk_position_orientation(self):
        return self.get_ee_position_orientation()

    def compute_forward_kinematics(self, frame, joints):
        assert frame == 'right_gripper'
        return (self.tcp + .25*(joints-self.start)[:3],
                Rotation.from_quat(np.roll(self.quat, -1)).as_matrix())

    def compute_inverse_kinematics(self, target_position, target_orientation, position_tolerance):
        np.testing.assert_allclose(self.quat, target_orientation, atol=1.e-7)
        goal = self.start.copy()
        goal[:3] += (target_position-self.tcp)/.25
        if self.sparse:
            return NS(joint_indices=None, joint_positions=np.array(goal.tolist()+[None, None])), True
        return NS(joint_indices=np.arange(7), joint_positions=goal), True

    def apply_action(self, action):
        np.testing.assert_array_equal(action.joint_indices, np.arange(7))
        assert action.joint_velocities is None and action.joint_efforts is None
        delta = action.joint_positions - self.joints
        assert np.linalg.norm(delta, np.inf) <= .02000001
        self.sent.append(action.joint_positions.copy())

    def step(self):
        self.velocity = (self.sent[-1]-self.joints)/.015
        self.joints = self.sent[-1].copy()

    def attach(self):
        self.attachment_attempts += 1
        raise AssertionError('An observation must not attach anything')


class ObserveTests(unittest.TestCase):
    def setUp(self):
        self.arm = Arm()
        self.skill = NS(agents_dict={self.arm.name: self.arm}, hold_agent=Mock())
        self.motion = ObserveMotion(self.skill, geometry=self.arm.frame())

    def tick(self):
        result = self.motion.tick()
        json.dumps(result, allow_nan=False)
        return result

    def blocked(self, reason):
        count = len(self.arm.sent)
        result = self.tick()
        self.assertEqual((result['status'], result['reason']), ('blocked', reason), result)
        self.assertEqual(result, self.tick())
        self.assertEqual(count, len(self.arm.sent))

    def success(self):
        commands = 0
        for i in range(MAX_STEPS):
            before = self.arm.joints.copy()
            result = self.tick()
            np.testing.assert_array_equal(self.arm.joints, before)
            if result['status'] != 'running':
                break
            commands += int(result['motion_phase']=='move')
            self.assertEqual(len(self.arm.sent), commands)
            self.arm.step()
            self.assertLessEqual(np.max(np.abs(self.arm.velocity)), 1.334)
        self.assertEqual(result['status'], 'ready', result)
        self.assertEqual(result['steps'], i)
        self.assertGreaterEqual(result['stable_steps'], STABLE_STEPS)
        lower, upper = (.020,.055) if self.motion.held else (.070,.13)
        self.assertTrue(lower <= result['travel_m'] <= upper)
        self.assertLessEqual(np.linalg.norm(np.subtract(result['tcp_m'], result['goal_m'])),.008)
        self.assertGreater(result['tcp_m'][2], self.arm.tcp[2])
        self.assertEqual(result, self.tick())
        self.assertEqual(len(self.arm.sent), commands)
        self.assertGreaterEqual(i - commands, STABLE_STEPS)
        self.assertEqual(result['motion_phase'],'ready')
        self.assertEqual(self.arm.attachment_attempts, 0)
        self.skill.hold_agent.assert_called_once_with('franka_0')

    def test_isaac_sparse_action_and_measured_stability(self):
        self.success()

    def test_explicit_seven_axis_action(self):
        self.arm.sparse = False
        self.success()

    def test_stalled_arm_never_requests_a_fresh_picture(self):
        for _ in range(MAX_STEPS):
            self.assertEqual(self.tick()['status'], 'running')
        self.blocked('observation_motion_timeout')
        self.assertEqual(len(self.arm.sent), MAX_STEPS)
        self.skill.hold_agent.assert_called_once_with('franka_0')

    def test_encoder_and_grasp_interlock(self):
        self.arm.fingers[0] = .03
        self.blocked('jaw_not_open')

    def test_requires_preheated_binding(self):
        self.arm._t4_finger_binding = None
        self.blocked('finger_contact_unavailable')

    def held_motion(self):
        self.arm.fingers[:] = [.034,.032]
        self.arm.sensor.get_rigid_body_raw_data.return_value = [object()]
        self.motion = ObserveMotion(self.skill, mode='inspect', geometry=self.arm.frame())

    def test_held_inspection_only_retracts_and_never_changes_aperture(self):
        self.held_motion()
        self.success()
        end = self.tick()
        np.testing.assert_allclose(end['tcp_m'][:2], self.arm.tcp[:2])
        np.testing.assert_allclose(self.arm.fingers,[.034,.032])

    def test_held_inspection_cancels_if_finger_bit_lost(self):
        self.held_motion()
        self.assertEqual(self.tick()['status'],'running')
        self.arm.step()
        self.arm.sensor.get_rigid_body_raw_data.return_value = []
        self.blocked('lost_finger_contact')
        self.skill.hold_agent.assert_called_once_with('franka_0')

    def test_held_inspection_cancels_on_jaw_drift(self):
        self.held_motion()
        self.assertEqual(self.tick()['status'],'running')
        self.arm.step()
        self.arm.fingers[0] -= .004
        self.blocked('jaw_not_stable')

    def test_corrupt_or_missing_depth_cannot_request_motion(self):
        for geometry, why in [
                (None,'missing_observation_depth'),
                (self.arm.frame(np.nan),'sparse_observation_depth'),
                (dict(self.arm.frame(),position_m=[0.,0.,0.]),'invalid_observation_calibration')]:
            self.motion = ObserveMotion(self.skill, geometry=geometry)
            self.blocked(why)

    def test_earlier_pose_cannot_clear_path(self):
        self.arm.tcp[0] += .02
        self.blocked('stale_observation_pose')

    def test_obstacle_blocks_before_first_arm_action(self):
        # Dense plane 2 cm in front of the camera already violates lens clearance.
        self.motion = ObserveMotion(self.skill, geometry=self.arm.frame(.02))
        self.blocked('obstructed_observation_path')

    def test_fk_curve_toward_visible_obstacle_is_rejected_before_driving(self):
        # This point clears each nominal stroke. The FK path bows toward it
        # within the 20 mm kinematic corridor, violating lens clearance.
        # At this off-axis pixel 23 mm axial depth means ~24.9 mm
        # Euclidean range. The elevated lens sweeps inside 23 mm only
        # on the injected curve. Keep the nominal corridor unblocked.
        self.motion.geometry['depth_m'][16,64] = .023
        original = self.arm.compute_forward_kinematics
        def curved(frame, joints):
            pos, rotation = original(frame, joints)
            if .025 < joints[2] < .045:
                pos += [.015, 0., -.009]
            return pos, rotation
        self.arm.compute_forward_kinematics = curved
        self.blocked('obstructed_observation_path')
        self.assertEqual(self.tick()['candidate_count'], 3)

    def test_live_curve_toward_visible_obstacle_cancels_drive(self):
        self.motion.geometry['depth_m'][16,64] = .023
        for _ in range(2):
            self.assertEqual(self.tick()['status'],'running')
            self.arm.step()
        self.arm.tcp += [.015, 0., -.009]
        self.blocked('obstructed_observation_path')
        self.skill.hold_agent.assert_called_once_with('franka_0')

    def test_search_adjusts_to_measured_scene_and_new_base(self):
        self.success()
        first_travel = self.tick()['travel_m']
        self.arm = Arm()
        self.arm.base += [-1.,3.,.7]
        self.arm.tcp = self.arm.base + [.36,-.091,.32]
        self.skill = NS(agents_dict={self.arm.name: self.arm}, hold_agent=Mock())
        self.motion = ObserveMotion(self.skill, mode='scan', geometry=self.arm.frame(.32))
        self.success()
        self.assertLess(self.tick()['travel_m'],first_travel)

    def test_contact_during_retreat_cancels_drive(self):
        self.assertEqual(self.tick()['status'], 'running')
        self.arm.step()
        self.arm.sensor.get_rigid_body_raw_data.return_value = [object()]
        self.blocked('finger_contact')
        self.skill.hold_agent.assert_called_once_with('franka_0')

    def test_no_motion_when_inverse_kinematics_fails(self):
        self.arm.compute_inverse_kinematics = Mock(return_value=(None, False))
        self.blocked('observation_ik_failed')

    def test_joint_commands_to_gripper_are_rejected(self):
        action = NS(joint_indices=None, joint_positions=np.zeros(9))
        self.arm.compute_inverse_kinematics = Mock(return_value=(action, True))
        self.blocked('non_arm_observation_ik')

    def test_reject_unsafe_sweep_before_first_action(self):
        original = self.arm.compute_forward_kinematics
        def unsafe(frame, joints):
            pos, rotation = original(frame, joints)
            if .08 < joints[2] < .12:
                pos[2] -= .05
            return pos, rotation
        self.arm.compute_forward_kinematics = unsafe
        self.blocked('unsafe_observation_path')

    def test_reject_overspeed_and_invalid_encoder(self):
        for speed, reason in [(2.2, 'observation_overspeed'), (float('nan'), 'invalid_proprioception')]:
            self.motion = ObserveMotion(self.skill, geometry=self.arm.frame())
            self.arm.velocity[0] = speed
            self.blocked(reason)

    def test_no_fallback_to_model_after_corrupt_pose(self):
        self.arm.get_ee_fk_position_orientation = lambda: (self.arm.tcp+[0., 0., .02], self.arm.quat)
        self.blocked('arm_model_pose_mismatch')

    def test_abort_if_base_moved(self):
        self.assertEqual(self.tick()['status'], 'running')
        self.arm.step()
        self.arm.base[0] += .005
        self.blocked('arm_base_moved')

    def test_displacement_catches_speed_violation_with_stale_velocity_sensor(self):
        times = iter((0.,.015))
        self.motion = ObserveMotion(self.skill,geometry=self.arm.frame(),clock=lambda: next(times))
        self.assertEqual(self.tick()['status'], 'running')
        self.arm.joints[0] -= .034
        self.blocked('observation_joint_jump')

    def test_stability_requires_three_consecutive_quiet_ticks(self):
        for _ in range(MAX_STEPS):
            result = self.tick()
            self.assertEqual(result['status'], 'running')
            self.arm.step()
            if result['stable_steps'] == 2:
                break
        self.assertEqual(result['stable_steps'], 2)
        self.arm.velocity[0] = .081
        for count in range(4):
            result = self.tick()
            self.assertEqual(result['stable_steps'], count)
            if count < 3:
                self.assertEqual(result['status'], 'running')
                self.arm.step()
        self.assertEqual(result['status'], 'ready')


class PitchArm(Arm):
    """Last three synthetic arm joints represent a small angular deflection."""
    permit_pitch = True

    def rotation(self, joints):
        return (Rotation.from_rotvec((joints-self.start)[-3:]) *
                Rotation.from_quat(np.roll(self.quat,-1)))

    def get_ee_position_orientation(self):
        return super().get_ee_position_orientation()[0], np.roll(self.rotation(self.joints).as_quat(),1)

    def compute_forward_kinematics(self, frame, joints):
        return super().compute_forward_kinematics(frame,joints)[0],self.rotation(joints).as_matrix()

    def compute_inverse_kinematics(self, target_position, target_orientation, position_tolerance):
        tilt = Rotation.from_quat(np.roll(target_orientation,-1))*self.rotation(self.start).inv()
        if not self.permit_pitch and tilt.magnitude()>.01:
            self.rejected = True
            return None,False
        action,_ = super().compute_inverse_kinematics(target_position,self.quat,position_tolerance)
        action.joint_positions[4:7] = self.start[4:7]+tilt.as_rotvec()
        return action,True


class SearchHistoryTests(unittest.TestCase):
    def setUp(self):
        self.arm = PitchArm()
        self.skill = NS(agents_dict={self.arm.name:self.arm}, hold_agent=Mock())
        self.rgb = np.full((96,128,3),60,dtype=np.uint8)
        self.candidate = dict(visual='succeeded',reason='one candidate',source_container='source',
            visibility='clear',target='unique',source_box=[.28,.28,.72,.72],object_box=[.4,.4,.6,.6],
            scope='precondition',object_xy=[.5,.5])

    def frame(self,seq=1):
        g = self.arm.frame()
        g.update(camera_id='arm', frame_id=seq,
            arm_chain_m=[(self.arm.base+[-.4,0,.1]).tolist()]*8+[g['hand_m'],g['tcp_m']])
        return g

    def test_four_search_moves_have_fresh_views_and_bounded_reach(self):
        observations = []
        pitched = False
        for seq in range(1,6):
            g = self.frame(seq)
            record = summarize(g,self.rgb,None)
            self.assertTrue(valid_summary(json.loads(json.dumps(record,allow_nan=False)),g))
            self.assertTrue(novel_view(observations,record))
            self.assertTrue(record['coverage'])
            self.assertIsNone(record['target_m'])
            observations.append(record)
            if seq==5:
                break
            move = ObserveMotion(self.skill,geometry=g,memory=observations)
            for n in range(MAX_STEPS+1):
                state = move.tick()
                if state['status']!='running':
                    break
                self.arm.step()
            self.assertEqual(state['status'],'ready',state)
            self.assertGreaterEqual(state['stable_steps'],3)
            self.assertEqual(state['steps'],n)
            self.assertEqual(state['search_views'],seq)
            if state['view_score']['pitch_rad']:
                self.assertGreater(seq,1)
                self.assertLessEqual(abs(state['view_score']['pitch_rad']),.070)
                self.assertLessEqual(state['pointing_error_rad'],.035)
                pitched = True
            self.assertGreaterEqual(state['view_score']['prior_separation_m'],.070-1.e-6)
            self.assertGreaterEqual(state['seen_cells'],len(record['coverage']))
            self.assertLessEqual(np.linalg.norm(np.subtract(state['tcp_m'],self.arm.tcp)),.22)
            self.assertGreaterEqual(state['tcp_m'][2],self.arm.tcp[2])
        self.assertFalse(novel_view(observations,dict(observations[0],frame_id=6)))
        self.assertEqual(self.arm.attachment_attempts,0)
        self.assertTrue(pitched)

    def test_tilt_rejected_by_ik_can_only_fall_back_to_a_checked_translation(self):
        self.arm.permit_pitch = False
        self.arm.rejected = False
        memory = []
        for seq in (1,2):
            g = self.frame(seq)
            memory.append(summarize(g,self.rgb,None))
            motion = ObserveMotion(self.skill,geometry=g,memory=memory)
            for _ in range(MAX_STEPS+1):
                result = motion.tick()
                if result['status']!='running':
                    break
                self.arm.step()
            self.assertEqual(result['status'],'ready',result)
            self.assertEqual(result['view_score']['pitch_rad'],0.)
        self.assertTrue(self.arm.rejected)

    def test_cues_are_measured_and_require_a_valid_source(self):
        g = self.frame()
        record = summarize(g,self.rgb,self.candidate)
        self.assertTrue(valid_summary(record,g))
        self.assertIsNotNone(record['target_m'])
        d = np.linalg.norm(np.subtract(record['target_m'],record['position_m']))
        self.assertAlmostEqual(d,.60,places=3)
        for output in (None,{},dict(self.candidate,source_container='other'),
                       dict(self.candidate,object_xy=[-1.,.2])):
            missing = summarize(g,self.rgb,output)
            self.assertIsNone(missing['source_m'])
            self.assertIsNone(missing['target_m'])
            self.assertEqual(missing['coverage'],record['coverage'])
        g['depth_m'][44:53,60:69] = np.nan
        self.assertIsNone(summarize(g,self.rgb,self.candidate)['target_m'])

    def test_memory_errors_cannot_issue_any_motion(self):
        g = self.frame()
        summary = summarize(g,self.rgb,None)
        for change in (dict(coverage=summary['coverage']*2),
                       dict(position_m=[1.,2.,3.]),dict(self_fraction=1.01),
                       dict(source_m=[0.,np.nan,0.]),dict(frame_id=100),dict(hidden=True)):
            altered = dict(summary,**change)
            self.assertFalse(valid_summary(altered,g))
            state = ObserveMotion(self.skill,geometry=g,memory=[altered]).tick()
            self.assertEqual(state['reason'],'inconsistent_view_history',state)
        state = ObserveMotion(self.skill,geometry=g,memory=[summary,summary]).tick()
        self.assertEqual(state['reason'],'inconsistent_view_history')
        self.assertFalse(self.arm.sent)

    def test_missing_measurements_have_no_coverage_or_cue(self):
        g = self.frame()
        for key in ('depth_m','arm_chain_m','jaw_m'):
            incomplete = dict(g)
            incomplete.pop(key)
            record = summarize(incomplete,self.rgb,self.candidate)
            self.assertTrue(valid_summary(record,g))
            self.assertFalse(record['coverage'])
            self.assertEqual(record['valid_fraction'],0.)
            self.assertIsNone(record['target_m'])
            state = ObserveMotion(self.skill,geometry=incomplete,memory=[record]).tick()
            self.assertEqual(state['status'],'blocked')
        self.assertFalse(self.arm.sent)

    def test_inconsistent_pose_cannot_supply_search_context(self):
        with self.assertRaisesRegex(ValueError,'invalid_view_pose'):
            summarize(dict(self.frame(),tcp_m=[np.nan]*3),self.rgb,None)
        with self.assertRaisesRegex(ValueError,'invalid_view_pose'):
            summarize(dict(self.frame(),frame_id=-1),self.rgb,None)
