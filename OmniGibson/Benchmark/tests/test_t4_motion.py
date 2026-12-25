"""Run the real pick loop against a stepped Z1 arm and fixed camera doubles."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_t1_apple_approach as approach
from test_t1_execution import Harness, pick
from execution_runtime import ExecutionPolicy, ExecutionRunner
import t1_skills
import t4_camera as camera
from t4_touch import configure_finger_contacts, warm_finger_contacts
from t3_observation import Live


DOG = 'aliengo_0'
ARM = 'franka_0'
APPLE = '/World/apple_agveuv_0'


class VisualMotionTests(unittest.TestCase):
    def execute(self, segments='4', contact=True, freeze=False, slip=False, touch=True, path=APPLE):
        calibration = approach.AppleApproachTests
        agent = approach.Z1Plant()
        agent.finger_link_names = ('gripperStator', 'gripperMover')
        agent.object_position = calibration.target.copy()
        skill = Harness(agent=agent, name=DOG)
        command = pick(DOG, 'aliengo_arm', path)
        command[DOG][1].update(waypoint_pos=[calibration.target.tolist()],
                               waypoint_ori=[calibration.orientation], visual_target=True)
        events, queries = [], []
        original = skill.aliengo_arm_pick

        def tick(**args):
            result = original(**args)
            info = result[2]
            events.append((info.get('wrist_command'), info.get('lift_segment'),
                           agent.position[2], info['phase']))
            return result

        def observe(name, path):
            queries.append(skill._pick_states[DOG]['phase'])
            return agent.object_position.copy(), agent.position.copy(), contact

        def step():
            previous = agent.position.copy()
            agent.frozen = freeze and bool(agent.attached_prim_list)
            agent.step()
            if agent.attached_prim_list and not slip:
                agent.object_position += agent.position - previous

        skill.aliengo_arm_pick = tick
        skill._grasp_observation = observe
        jaw = (calibration.offset, dict(distal_centres_stator_m=calibration.tips))
        def tactile():
            ready = skill._pick_states[DOG]['phase']=='contact_check'
            return list(agent.finger_link_names) if touch and ready else []

        with patch.dict(os.environ, COHERENT_T4_LIFT_SEGMENTS=segments), \
                patch('apple_approach.open_jaw_geometry', return_value=jaw), \
                patch('t1_skills._finger_contact_reader', return_value=tactile), \
                redirect_stdout(io.StringIO()):
            runner = ExecutionRunner(skill, step, ExecutionPolicy(stall_steps=30))
            result = runner.run(command)[DOG]
        self.assertEqual(runner.task_steps, len(events))
        self.assertTrue(set(queries) <= {'contact_check', 'verify'}, queries)
        if not touch:
            self.assertFalse(queries)
        return result, events

    def test_anonymous_touch_precedes_interlock_on_an_unfamiliar_visual_target(self):
        result, events = self.execute(path='/World/unfamiliar')
        self.assertTrue(result['success'],result)
        self.assertIn('descend',[e[0] for e in events])
        result, events = self.execute(touch=False)
        self.assertFalse(result['success'])
        self.assertNotIn('lift',[e[0] for e in events])

    def test_default_spacing_and_actual_lift_with_private_pose_blocked(self):
        result, events = self.execute()
        self.assertTrue(result['success'], result)
        self.assertEqual(result['info']['verification_frames'], 5)
        commands = [cmd for cmd, _, _, _ in events if cmd]
        self.assertEqual(sorted(set(commands), key=commands.index), ['descend', 'close', 'lift', 'lift_end'])
        self.assertTrue(all(cmd is None for cmd, _, _, phase in events if phase == 'verify'))
        lift = [(at, height) for cmd, at, height, _ in events if cmd in ('lift','lift_end')]
        self.assertEqual(sorted(set(at for at, _ in lift)), [1, 2, 3, 4])
        start = lift[0][1]
        for at in range(1, 5):
            height = next(z for i, z in lift if i == at)
            self.assertAlmostEqual(height - start, (at - 1) * .015, delta=.0051)
        self.assertAlmostEqual(lift[-1][1] - start, .060, delta=.0051)

    def test_one_segment_reference_retains_original_endpoint(self):
        result, events = self.execute(segments='1')
        self.assertTrue(result['success'], result)
        self.assertEqual({at for cmd, at, _, _ in events if cmd in ('lift','lift_end')}, {1})

    def test_contact_interlock_and_verification_still_veto_failure(self):
        result, events = self.execute(contact=False)
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['reason'], 'empty_grasp_or_missing_contact')
        self.assertNotIn('lift', [e[0] for e in events])
        result, _ = self.execute(slip=True)
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['reason'], 'grasp_lift_verification_failed')

    def test_stalled_wrist_cannot_count_commanded_lifts_as_arrivals(self):
        result, events = self.execute(freeze=True)
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['reason'], 'no_progress')
        self.assertEqual({at for cmd, at, _, _ in events if cmd in ('lift','lift_end')}, {1})

    def test_invalid_segment_count_is_rejected_before_actuation(self):
        for invalid in ('0', '-1', '1.5', '9', ''):
            skill = Harness(name=DOG)
            with patch.dict(os.environ, COHERENT_T4_LIFT_SEGMENTS=invalid), \
                    self.assertRaisesRegex(ValueError, 'LIFT_SEGMENTS'):
                skill.aliengo_arm_pick(DOG, APPLE, [[0., 0., 0.]], [[1., 0., 0., 0.]],
                                       0, visual_target=True)
            self.assertEqual(skill.agent.control_count, 0)
            self.assertNotIn(DOG, skill._pick_states)

    def test_franka_basket_alignment_uses_visual_target_without_private_position(self):
        skill = Harness()
        visual = np.array([[.15, 0., .45]])
        skill.agent.position = visual[0] + [0., 0., .009]
        skill._pick_states[ARM] = dict(phase='approach', target=APPLE, index=0,
                                       above_basket=True, visual_target=True)
        with patch.object(skill, '_grasp_observation', side_effect=AssertionError), \
                patch.object(skill, '_franka_move_to_pose', return_value=(True, True, {})), \
                patch('t1_skills._jaw_poses', return_value={}), \
                patch('t1_skills._finger_contact_reader', return_value=lambda: []):
            for _ in range(2):
                _, _, info = skill.franka_pick(ARM, APPLE, visual, [[0., 1., 0., 0.]],
                                               0, visual_target=True)
                self.assertNotIn('live_apple_m', info)
                self.assertEqual(info['wrist_command'], 'descend')
        self.assertEqual(skill._pick_states[ARM]['phase'], 'close')

    def test_franka_lift_end_is_measured_without_target_state(self):
        skill = Harness()
        wrist = np.array([.32, -.12, .42])
        skill.agent.position = wrist.copy()
        state = dict(phase='lift', target='/World/unfamiliar', index=0,
                     visual_target=True, lift=wrist+[0.,0.,.06], lift_segments=4,
                     orientation=[0.,1.,0.,0.], basket_trace=[])
        skill._pick_states[ARM] = state
        commands = []
        with patch.object(skill, '_grasp_observation', side_effect=AssertionError), \
                patch.object(skill, '_franka_move_to_pose', return_value=(True, True, {})):
            for rise in (0., .015, .030, .045, .060):
                skill.agent.position = wrist+[0.,0.,rise]
                _, _, info = skill.franka_pick(ARM, state['target'], [wrist.tolist()],
                                                [[0.,1.,0.,0.]], 0, visual_target=True)
                commands.append(info['wrist_command'])
        self.assertEqual(commands, ['lift']*4 + ['lift_end'])
        self.assertEqual(state['phase'], 'verify')

    def test_touch_bits_are_read_from_own_jaw_without_target_identity(self):
        api, reader = Mock(), Mock()
        fingers = ('gripperStator', 'gripperMover')
        agent = NS(name=DOG, prim_path='/World/'+DOG)
        paths = [agent.prim_path+'/'+finger for finger in fingers]
        reader.get_rigid_body_raw_data.side_effect = [[], [], [object()], []]
        sensor = NS(acquire_contact_sensor_interface=lambda: reader)
        stage = Mock()
        usd = NS(get_context=lambda: NS(get_stage=lambda: stage))
        modules = {'omni': NS(usd=usd), 'omni.usd': usd, 'omni.isaac': NS(),
                   'omni.isaac.sensor': NS(_sensor=sensor), 'pxr': NS(PhysxSchema=api)}
        with patch.dict(sys.modules, modules):
            configure_finger_contacts(agent)
            warm_finger_contacts(agent)
        # Movement must not need any of the omitted USD or setup interfaces.
        read = t1_skills._finger_contact_reader(agent, fingers)
        self.assertEqual(read(), ['gripperStator'])
        self.assertEqual([c[0][0] for c in reader.get_rigid_body_raw_data.call_args_list],
                         paths + paths)
        reader.decode_body_name.assert_not_called()


class WristMountTests(unittest.TestCase):
    def new_camera(self, mode, wrist):
        sim = NS(current_time=1., current_time_step_index=15, render=Mock())
        agents = [NS(name=name) for name in camera.MOUNTS]
        with patch.dict(os.environ, COHERENT_T4_MODE=mode, COHERENT_T4_WRIST_MOUNT=wrist):
            return camera.RobotCamera(NS(sim=sim), NS(agents=agents))

    def test_wrist_mount_is_fixed_and_one_camera_is_reused_for_rgbd(self):
        original = self.new_camera('vlm', 'original')
        moved = self.new_camera('vlm', 'offset')
        self.assertEqual(original.mounts, camera.MOUNTS)
        self.assertEqual(len(moved.mounts), 3)
        self.assertEqual([a for a in moved.mounts if moved.mounts[a] != original.mounts[a]], [DOG])
        viewport = Mock()
        with patch.object(Live, 'pose', return_value=(np.zeros(3), [1., 0., 0., 0.])) as pose, \
                patch.object(camera, '_new_camera', return_value=viewport) as create, \
                patch.object(moved, '_read', return_value={}), \
                patch.dict(os.environ, COHERENT_T4_WRIST_MOUNT='original'):
            for depth in (False, True, True):
                moved.capture(DOG, depth=depth)
                np.testing.assert_allclose(moved.diagnostics[DOG]['last']['position_m'], [-.02,.12,.03])
                self.assertEqual(moved.diagnostics[DOG]['aim_m'], [.14,0.,0.])
        create.assert_called_once_with(moved.sim, DOG)
        self.assertTrue(all(c[0] == ('/World/aliengo_0/gripperStator',) for c in pose.call_args_list))
        self.assertEqual(list(moved.cameras), [DOG])

    def test_shadow_preserves_old_mount_and_bad_names_fail_closed(self):
        self.assertEqual(self.new_camera('shadow', 'offset').mounts, camera.MOUNTS)
        with self.assertRaisesRegex(ValueError, 'WRIST_MOUNT'):
            self.new_camera('vlm', 'track')
