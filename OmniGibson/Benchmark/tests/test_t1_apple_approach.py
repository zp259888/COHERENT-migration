"""Exercise the normal pick entry point including the measured v4 target jump."""
import json
import os
from types import SimpleNamespace
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_t1_execution import Agent, Harness, pick
from execution_runtime import ExecutionPolicy, ExecutionRunner
from apple_approach import distal_center, limited_orientation, rotation


from z1_joint_approach import ArmModel


class Z1Plant(Agent):
    """Drive the arm subset and measure the wrist by FK after each step."""
    def __init__(self):
        super().__init__()
        self.urdf_path = os.getenv('T1_Z1_TEST_URDF', str(Path(__file__).with_name('z1_test_chain.urdf')))
        self.model = ArmModel(self.urdf_path)
        self.q = np.zeros(6)
        self.q_cmd = self.q.copy()
        self.base = np.array([3.14625, 7.3694, .46])
        self.commands = []
        self.update_pose()

    def get_joint_names(self):
        return self.model.names

    def get_joints_subset(self):
        return SimpleNamespace(get_joint_positions=lambda: self.q.copy(),
                               apply_action=lambda joint_positions: self.apply_action(joint_positions))

    def apply_action(self, action):
        self.q_cmd = np.asarray(action).copy()
        self.commands.append(self.q_cmd.copy())

    def get_arm_base_position_orientation(self):
        return self.base.copy(), np.array([1., 0., 0., 0.])

    def set_curr_position_orientation(self, position, orientation):
        self.base_position = np.asarray(position).copy()

    def get_curr_position_orientation(self):
        return self.base_position.copy(), np.array([1., 0., 0., 0.])

    def compute_inverse_kinematics(self, target_position, target_orientation):
        try:
            return self.model.pregrasp(self.q, target_position-self.base, rotation(target_orientation)), True
        except ValueError:
            return self.q.copy(), False

    def update_pose(self):
        pos, rot = self.model.pose(self.q)
        self.position = self.base + pos
        self.orientation = rot.as_quat()[[3,0,1,2]]

    def step(self):
        self.gripper.step()
        if not self.frozen:
            self.q += np.clip(self.q_cmd-self.q, -.025, .025)
            self.update_pose()


class AppleApproachTests(TestCase):
    name = 'aliengo_0'
    path = '/World/apple_agveuv_0'
    target = np.array([3.5837450027, 7.41827631, .4235953987])
    shifted = np.array([3.3023705482, 7.4011311531, .4069360495])
    orientation = [2**-.5, 0., 2**-.5, 0.]
    tips = [[.1373112, .00002522, -.02047317], [.0493269, 0., .09158417]]
    offset = np.mean(tips, axis=0)
    offset[0] = tips[0][0] - .01

    def experiment(self, jumps=(), geometry_error=None, frozen=False, contacts=True):
        h = Harness(agent=Z1Plant(), name=self.name)
        a = h.agent
        a.object_position = self.target.copy()
        a.frozen = frozen
        a.contact = contacts
        cmd = pick(self.name, 'aliengo_arm', self.path)
        cmd[self.name][1].update(waypoint_pos=[self.target.tolist()], waypoint_ori=[self.orientation])
        samples = []
        def observe(name, path):
            h._last_grasp_evidence[name] = dict(target_position=a.object_position.tolist(),
                                                touching_fingers=[], contact_pairs=[])
            return a.object_position.copy(), a.position.copy(), a.contact
        h._grasp_observation = observe
        def step():
            state = h._pick_states[self.name]
            approach = state.get('approach')
            if approach is not None:
                samples.append((approach.phase, state['phase'], a.position.copy(), a.object_position.copy()))
                if approach.phase == 'descend' and approach.attempt in jumps and state['phase'] == 'approach':
                    a.object_position = (self.shifted if approach.attempt == 1 else self.target).copy()
            # Follow the wrist at fixed offset after a real contact gate in the mock plant.
            prev_object, prev_wrist = a.object_position.copy(), a.position.copy()
            a.step()
            if a.attached_prim_list:
                a.object_position = prev_object + a.position - prev_wrist
        with patch('apple_approach.open_jaw_geometry', return_value=(self.offset, dict(distal_centres_stator_m=self.tips)),
                   side_effect=geometry_error):
            res = ExecutionRunner(h, step, ExecutionPolicy(stall_steps=30)).run(cmd)[self.name]
        json.dumps(res, allow_nan=False)
        return res, a, samples

    def test_success_approaches_above_and_offsets_wrist(self):
        res, a, samples = self.experiment()
        self.assertTrue(res['success'], res)
        close = next(s for s in samples if s[1] == 'close')
        np.testing.assert_allclose(close[2]+rotation(self.orientation).apply(self.offset),
                                   self.target, atol=.009)
        first_descent = next(s for s in samples if s[0] == 'descend')
        self.assertGreater(first_descent[2][2] - close[2][2], .06)
        self.assertEqual((a.attach_count, res['info']['verification_frames']), (1, 5))

    def test_folded_arm_uses_limit_valid_joint_path(self):
        res, a, samples = self.experiment()
        self.assertTrue(res['success'], res)
        plan = next(t['joint_plan'] for t in res['info']['approach_trace'] if 'joint_plan' in t)
        points = np.linspace(plan['start_rad'], plan['goal_rad'], plan['waypoints']+1)[1:]
        # Each commanded waypoint must appear in sequence before any descent IK.
        pos = 0
        for q in a.commands:
            if np.allclose(q, points[pos]):
                pos += 1
                if pos == len(points):
                    break
        self.assertEqual(pos, len(points))
        self.assertTrue(np.all(points >= a.model.bounds[0]) and np.all(points <= a.model.bounds[1]))
        self.assertLess(a.commands[0][2], 0.)
        self.assertGreater(a.commands[0][1], 0.)
        self.assertLessEqual(np.max(np.abs(np.diff(np.vstack((np.zeros(6), points)),axis=0))),
                             np.deg2rad(2.)+1e-10)
        self.assertGreaterEqual(plan['min_marker_height_m'], plan['clearance_floor_m'])

    def test_pose_disagreement_blocks_actuation(self):
        from z1_joint_approach import JointApproach
        a = Z1Plant()
        goal = self.target - rotation(self.orientation).apply(self.offset)
        goal[2] = a.position[2]
        base, q = a.get_arm_base_position_orientation()
        plan = JointApproach(a, base, q, goal, self.orientation, self.target[2], self.tips)
        done, ok, info = plan.step(base, q, a.position+.1, a.orientation)
        self.assertTrue(done and not ok)
        self.assertEqual(info['reason'], 'arm_model_pose_mismatch')
        self.assertFalse(a.commands)

    def test_unreachable_endpoint_sends_no_joint_action(self):
        from z1_joint_approach import JointApproach
        a = Z1Plant()
        base, q = a.get_arm_base_position_orientation()
        with self.assertRaisesRegex(ValueError, 'No verified pre-grasp'):
            JointApproach(a, base, q, base+[3,0,.3], self.orientation, self.target[2], self.tips)
        self.assertFalse(a.commands)

    def test_reacquires_after_measured_jump(self):
        res, a, samples = self.experiment((1,))
        self.assertTrue(res['success'], res)
        trace = res['info']['approach_trace']
        self.assertEqual(sum(t['phase']=='target_displaced' for t in trace), 1)
        self.assertGreaterEqual(sum(s[0]=='settle' for s in samples), 5)
        close = next(s for s in samples if s[1]=='close')
        np.testing.assert_allclose(close[2]+rotation(self.orientation).apply(self.offset),
                                   self.shifted, atol=.009)

    def test_repeated_jump_terminates_without_binding(self):
        res, a, samples = self.experiment((1, 2))
        self.assertEqual(res['info']['reason'], 'target_displaced_again')
        self.assertEqual(a.attach_count, 0)
        self.assertGreater(res['info']['target_drift_m'], .28)

    def test_stall_keeps_geometry_and_live_evidence(self):
        res, a, _ = self.experiment(frozen=True)
        self.assertEqual(res['info']['reason'], 'no_progress')
        self.assertIn('wrist_goal_m', res['info'])
        self.assertIn('target_position', res['info']['grasp_evidence'])
        self.assertEqual(a.attach_count, 0)

    def test_missing_geometry_fails_with_evidence(self):
        res, a, _ = self.experiment(geometry_error=ValueError('no collision mesh'))
        self.assertEqual(res['info']['reason'], 'finger_geometry_unavailable')
        self.assertEqual(a.attach_count, 0)

    def test_final_approach_cannot_substitute_for_contact(self):
        res, a, _ = self.experiment(contacts=False)
        self.assertEqual(res['info']['reason'], 'empty_grasp_or_missing_contact')
        self.assertEqual(a.attach_count, 0)

    def test_distal_band_ignores_housing(self):
        cloud = [[0, -.06, 0], [.01, .06, 0], [.1, .02, -.01], [.1, .03, .01]]
        np.testing.assert_allclose(distal_center(cloud), [.1, .025, 0])

    def test_single_finger_contact_stops_descent_without_another_ik(self):
        from apple_approach import AppleApproach
        q = self.orientation
        wrist = self.target - rotation(q).apply(self.offset)
        wrist[2] += .03
        approach = AppleApproach(self.target,q,wrist,q,self.offset,{})
        approach.phase = 'descend'
        def no_move(*args):
            self.fail('issued a motion command into contact')
        evidence = {'touching_fingers':['gripperStator']}
        done, ok, info = approach.tick(self.target,wrist,q,evidence,no_move,no_move)
        self.assertTrue(done and ok)
        self.assertEqual(info['transition'], 'contact_triggered_close')
        wrist[2] += .05
        done, ok, info = approach.tick(self.target,wrist,q,evidence,no_move,no_move)
        self.assertTrue(done and not ok)
        self.assertEqual(info['reason'], 'early_finger_contact_outside_grasp_region')

    def test_rotation_step_uses_shortest_arc(self):
        actual = limited_orientation([1,0,0,0], -np.asarray(self.orientation))
        self.assertAlmostEqual(np.linalg.norm(rotation(actual).as_rotvec()), .10)

    def test_open_jaw_reads_link_relative_collision_geometry(self):
        from types import SimpleNamespace as NS
        from unittest.mock import MagicMock
        from apple_approach import open_jaw_geometry

        # USD body is authored at x=100; PhysX reads x=3. A 1 cm
        # local collision offset and 2x body scale must survive conversion.
        mesh_type = MagicMock()
        collision = MagicMock()
        cloud = [[0., 0., 0.], [.04, -.01, 0.], [.04, .01, 0.]]
        mesh_type.return_value.GetPointsAttr.return_value.Get.return_value = cloud
        collision.return_value.GetCollisionEnabledAttr.return_value.Get.return_value = True
        matrices, bodies, meshes = {}, {}, {}
        for name in ('stator','mover'):
            body, mesh = MagicMock(), MagicMock()
            body.IsValid.return_value = True
            mesh.IsA.side_effect = lambda schema: schema is mesh_type
            mesh.GetPath.return_value = '/World/dog/'+name+'/shape'
            tf = np.diag([2., 2., 2., 1.])
            tf[3, 0] = 100.
            shape = tf.copy()
            shape[3, 0] += .02
            matrices[body], matrices[mesh] = tf, shape
            bodies['/World/dog/'+name], meshes[body] = body, mesh
        get_stage = NS(GetPrimAtPath=bodies.__getitem__)
        modules = {
            'omni': MagicMock(), 'omni.usd': MagicMock(),
            'pxr': NS(Usd=NS(PrimRange=lambda b,p: [meshes[b]], TraverseInstanceProxies=lambda: True,
                             TimeCode=NS(Default=lambda: 0)),
                      UsdGeom=NS(Mesh=mesh_type, XformCache=lambda t: NS(GetLocalToWorldTransform=matrices.__getitem__)),
                      UsdPhysics=NS(CollisionAPI=collision))}
        modules['omni'].usd = modules['omni.usd']
        modules['omni.usd'].get_context.return_value.get_stage.return_value = get_stage
        q = self.orientation
        world = np.array([3., 2., 1.])
        def pose(name):
            return world + rotation(q).apply([0., .04 if name=='mover' else 0., 0.]), q
        agent = NS(prim_path='/World/dog', get_ee_position_orientation=lambda: (world,q),
                   finger_link_names=['stator','mover'], _physics_link_pose=pose)
        with patch.dict(sys.modules, modules):
            offset, detail = open_jaw_geometry(agent)
        np.testing.assert_allclose(offset, [.09, .02, 0.], atol=1e-9)
        self.assertEqual(len(detail['collision_shapes']), 2)
