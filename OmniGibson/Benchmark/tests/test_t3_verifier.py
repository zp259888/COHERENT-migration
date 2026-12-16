"""Physical interfaces mocked at measurement boundaries. Real Runner and SkillSet."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_t1_execution import Harness, Agent, move
from test_t1_carry import carrier
from execution_runtime import ExecutionRunner, ExecutionPolicy
from skill_verifier import MeromVerifier, classify, valid_path, ARM, DOG, UAV, GOAL
from t3_observation import Live, basket_frame, APPLE, TRAY
from apple_constraint import unbind, joint_owner


class PhysicalTests(unittest.TestCase):
    def test_live_dynamic_control_sample_success_invalid_handle_and_nonfinite(self):
        from t3_goal import rigid_sample
        usd = NS(get_context=lambda:NS(get_stage=lambda:object()))
        pose = NS(p=[100.,200.,300.],r=[0.,0.,0.,1.])
        dc = NS(get_rigid_body=lambda p:1, get_rigid_body_pose=lambda h:pose,
                get_rigid_body_linear_velocity=lambda h:[0.,1.,0.],
                get_rigid_body_angular_velocity=lambda h:[0.,0.,.2])
        api = NS(INVALID_HANDLE=-1, acquire_dynamic_control_interface=lambda:dc)
        with patch.dict(sys.modules,{'omni':NS(usd=usd), 'omni.usd':usd,
                'omni.isaac.dynamic_control':NS(_dynamic_control=api),
                'pxr':NS(UsdGeom=NS(GetStageMetersPerUnit=lambda s:.01))}):
            measurement = rigid_sample(APPLE+'/base_link')
            self.assertTrue(measurement['valid'])
            self.assertEqual(measurement['position_m'],[1.,2.,3.])
            self.assertEqual(measurement['linear_velocity_m_s'],[0.,.01,0.])
            pose.p = [np.nan]*3
            self.assertFalse(rigid_sample(APPLE)['valid'])
            dc.get_rigid_body = lambda p:-1
            self.assertIn('handle',rigid_sample(APPLE)['error'])

    def test_live_tray_reads_mesh_scale_and_remeasures_moving_body(self):
        live = Live(Harness())
        extents = {TRAY+'/collisions/shopping_basket_nedrsh_base_link_0':
                         [[-.253,-.144,-.161],[.249,.145,-.161]],
                   TRAY+'/visuals':[[-.307,-.198,-.161],[.307,.198,.1675]]}
        stage = NS(GetPrimAtPath=lambda path:NS(GetAttribute=lambda key:NS(Get=lambda:extents[path])))
        geom = NS(GetStageMetersPerUnit=lambda s:1., Xformable=lambda p:
                  NS(ComputeLocalToWorldTransform=lambda t:np.diag([.3,.45,.15,1.])))
        modules = {'omnigibson':NS(sim=NS(stage=stage)),
                   'pxr':NS(UsdGeom=geom,Usd=NS(TimeCode=NS(Default=lambda:0)))}
        poses = {TRAY:[1.,2.,.174],APPLE+'/base_link':[1.,2.,.181]}
        live.pose = lambda path:(np.array(poses[path]), [1.,0.,0.,0.])
        with patch.dict(sys.modules,modules):
            tray = live.basket()
            self.assertTrue(tray['inside'])
            self.assertAlmostEqual(tray['upper_m'][0],.249*.3-.032)
            poses[TRAY][0] += .08
            self.assertFalse(live.basket()['inside'])

    def test_pose_classes_are_inclusive_and_use_worst_dimension(self):
        self.assertEqual(classify(dict(position_m=.015,orientation_rad=.1)), 'sufficient')
        self.assertEqual(classify(dict(position_m=.015,orientation_rad=.2)), 'marginal')
        self.assertEqual(classify(dict(position_m=.030,orientation_rad=.05)), 'marginal')
        self.assertEqual(classify(dict(position_m=.030001,orientation_rad=.05)), 'not_arrived')
        with self.assertRaises(ValueError):
            classify(dict(position_m=np.nan))

    def test_invalid_path_is_never_an_arrival(self):
        args = move()[ARM][1]
        for field, value in [('waypoint_ind',1),('waypoint_pos',[[np.inf,0,0]]),
                             ('waypoint_pos',[]), ('waypoint_ori',[[2,0,0,0]])]:
            self.assertFalse(valid_path(dict(args, **{field:value})))

    def test_rotating_nonsquare_basket(self):
        center = [1., 2., .174]
        point = [1.04, 2., .181]
        def probe(q):
            return basket_frame(point, center, q, [[-.253,-.144,-.161],[.249,.145,-.161]],
                                .1675,[.3,.45,.15])
        self.assertTrue(probe([1.,0.,0.,0.])['inside'])
        rotated = probe([.70710678,0.,0.,.70710678])
        self.assertFalse(rotated['inside'])
        np.testing.assert_allclose(rotated['apple_local_m'], [0.,-.04,.007], atol=1.e-6)
        point[0] = 1.
        for point[2] in (.155, .25):
            self.assertFalse(probe([1.,0.,0.,0.])['inside'])

    def test_no_silent_fallback_for_bad_mesh_or_pose(self):
        for scale, quat in (([0.,1.,1.],[1.,0.,0.,0.]), ([1.,1.,1.],[0.]*4)):
            with self.assertRaises(ValueError):
                basket_frame([0.]*3,[0.]*3,quat,[[-.1]*3,[.1]*3],.15,scale)

    def test_no_pose_writes_on_registration_with_missing_joint(self):
        for kind in ('aliengo','franka','quadrotor'):
            obj = carrier(kind)
            obj.attached_prim_list = [APPLE, APPLE+'/base_link']
            obj._t1_carry_joint = False
            obj.attach()  # legacy transform APIs intentionally absent

    def test_joint_and_python_owner_must_agree(self):
        h = Harness()
        agent = h.agent
        live = Live(h)
        with patch('apple_constraint.joint_owner',return_value='/World/franka_0/panda_hand'):
            self.assertEqual(live.owner(), 'inconsistent')
            agent.attached_prim_list = [APPLE]
            agent._t1_carry_joint = True
            self.assertEqual(live.owner(), ARM)
            h.agents_dict[DOG] = Agent()
            h.agents_dict[DOG].attached_prim_list = [APPLE]
            self.assertEqual(live.owner(), 'inconsistent')
            with patch('apple_constraint.unbind') as remove:
                live.invalidate()
                remove.assert_called_once()
            self.assertTrue(all(not a.attached_prim_list for a in h.agents_dict.values()))

    def test_usd_joint_targets_and_stale_detach(self):
        removed = []
        targets = {'physics:body0':[TRAY], 'physics:body1':[APPLE+'/base_link']}
        prim = NS(IsValid=lambda: not removed, GetAttribute=lambda key:None,
                  GetTypeName=lambda:'PhysicsFixedJoint',
                  GetRelationship=lambda key:NS(GetTargets=lambda:targets[key]))
        stage = NS(GetPrimAtPath=lambda path:prim, RemovePrim=lambda p:removed.append(p) or True)
        with patch.dict(sys.modules,{'omnigibson':NS(sim=NS(stage=stage))}):
            self.assertEqual(joint_owner(),TRAY)
            with self.assertRaises(ValueError):
                unbind('/World/franka_0/panda_hand')
            self.assertFalse(removed)
            unbind(TRAY)
            unbind(TRAY)
            self.assertIsNone(joint_owner())
            self.assertEqual(len(removed),1)

    def test_real_arm_move_post_step_and_budget(self):
        h = Harness()
        h.verifier = MeromVerifier(h)
        with patch('apple_constraint.joint_owner',return_value=None):
            end = ExecutionRunner(h,h.agent.step).run(move())[ARM]
        self.assertTrue(end['success'])
        check = end['info']['verification']
        self.assertIn(check['arrival'], ('sufficient','marginal'))
        self.assertEqual(check['arrival_steps'],end['steps_used'])
        self.assertEqual(check['task_budget_at_arrival'],end['budget_remaining'])

    def test_post_step_displacement_overrides_real_controller(self):
        h = Harness()
        h.verifier = MeromVerifier(h)
        def disturbances():
            done = h._waypoint_progress.get((ARM,'franka')) == 1
            h.agent.step()
            if done:
                h.agent.position[0] += .09
        with patch('apple_constraint.joint_owner',return_value=None):
            end = ExecutionRunner(h,disturbances).run(move())[ARM]
        self.assertFalse(end['success'])
        self.assertEqual(end['reason'],'post_step_pose_mismatch')

    def test_unknown_after_control_does_not_repeat_motion(self):
        h = Harness()
        h.verifier = MeromVerifier(h)
        calls = []
        def finish(agent_name):
            calls.append(agent_name)
            return True, True, {}
        h.franka_probe = finish
        with patch('apple_constraint.joint_owner',side_effect=[None, ValueError('occluded'), None]):
            end = ExecutionRunner(h,h.agent.step).run({ARM:['franka_probe',{}]})[ARM]
        self.assertTrue(end['success'])
        self.assertEqual(calls,[ARM])
        self.assertEqual(end['steps_used'],2)

    def test_zero_step_does_not_initialize_or_cleanup_agent(self):
        h = Harness()
        runner = ExecutionRunner(h,h.agent.step,ExecutionPolicy(task_steps=1))
        runner.run({ARM:['instant',{}]})
        with patch.object(h,'begin_command') as begin, patch.object(h,'end_command') as end:
            result = runner.run(move())[ARM]
            begin.assert_not_called()
            end.assert_not_called()
        self.assertEqual(result['phase'],result['info']['phase'])
        self.assertEqual(result['phase'],'pre_execution')
        self.assertFalse(result['info']['execution_started'])
        self.assertFalse(result['info']['operation_started'])
        self.assertEqual(result['steps_used'],0)

    def test_real_loading_uses_live_center_even_when_command_xy_matches(self):
        h = Harness(name=DOG)
        h.agent.set_attach_prim(APPLE)
        h.aliengo_dog_stand_still = lambda name: None
        h.aliengo_arm_move_with_waypoints = lambda *args: (True,True,{})
        h._aliengo_arm_move_to_pose = lambda *args: (True,True,{})
        h._placement_observation = lambda *args: (np.zeros(3), [TRAY], dict(geometry_supported=False))
        h.verifier = NS(live=NS(basket=lambda:dict(inside=False,center_xy_m=[.15,0.])))
        tick = lambda:h.aliengo_arm_place(DOG, [[0.,0.,0.]], [[1.,0.,0.,0.]], 0, TRAY)
        for _ in range(5):
            done, ok, info = tick()
            self.assertFalse(done)
            self.assertFalse(ok)
        self.assertAlmostEqual(info['xy_error_m'],.15)
        self.assertEqual(info['support_contacts'],[])
        self.assertIn(APPLE,h.agent.attached_prim_list)

    def test_real_goal_holds_without_issuing_an_extra_step(self):
        from t3_goal import stability
        h = Harness()
        sensor = NS(owner=lambda:None,
            sample=lambda:dict(valid=True,position_m=[1.,2.,3.],linear_velocity_m_s=[0.]*3,
                               angular_velocity_rad_s=[0.]*3),
            goal=lambda samples:dict(stability(list(samples)),released=True,carry_joint_present=False,
                 basket_probe=dict(floor_enclosed=True,floor_source='/World/wicker_basket_dgkhyn_0/base_link',
                                   gap_m=0.,xy_error_m=0.)))
        h.verifier = MeromVerifier(h,sensor)
        h.verifier.stage = 'placed'
        steps = []
        runner = ExecutionRunner(h,lambda:steps.append(True),ExecutionPolicy(task_steps=20))
        end = runner.run({ARM:[GOAL,{}]})[ARM]
        self.assertTrue(end['success'])
        self.assertEqual(len(steps),20)
        self.assertEqual(end['budget_remaining'],0)

    def test_final_command_requires_verified_place(self):
        h = Harness()
        h.verifier = MeromVerifier(h)
        with patch('apple_constraint.joint_owner',return_value=None):
            end = ExecutionRunner(h,h.agent.step).run({ARM:[GOAL,{}]})[ARM]
        self.assertEqual(end['steps_used'],0)
        self.assertEqual(end['reason'],'prerequisite_unverified')


if __name__ == '__main__':
    unittest.main()
