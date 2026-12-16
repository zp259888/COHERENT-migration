"""Regression checks for scaled tray pickup. No Isaac runtime or assets required."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import apple_constraint as joint
from execution_runtime import ExecutionRunner, ExecutionPolicy
from skill_verifier import MeromVerifier, DOG, UAV, BIND
from t3_config import POLICY
from test_t1_execution import Harness, Agent, move


class JointTests(unittest.TestCase):
    def test_both_world_anchors_match_with_scaled_rotated_actors(self):
        gen = np.random.RandomState(12015)
        # Include the actual v1 local position and a wide range of placements.
        for i in range(100):
            r = Rotation.from_rotvec(gen.randn(3))
            s = Rotation.from_rotvec(gen.randn(3))
            p = gen.uniform(-8.,8.,size=3)
            point = ([-.00073432922,-.00022757054,.00542397797] if i == 0
                     else gen.uniform(-.03,.03,size=3))
            c = p+r.apply(point)
            scale = np.full(3,.75) if i%2 else gen.uniform(.05,2.,size=3)
            (x,a),(y,b) = joint.tray_frames(p,r,c,s,scale)
            np.testing.assert_allclose(p+r.apply(x*[.3,.45,.15]),c+s.apply(y*scale),atol=1e-9)
            np.testing.assert_allclose((r*Rotation.from_quat(a)).as_matrix(),
                                       (s*Rotation.from_quat(b)).as_matrix(),atol=1e-9)
            np.testing.assert_array_equal(x, [0.,0.,0.])
        with self.assertRaises(ValueError):
            joint.tray_frames(p,r,c,s,[1,0,1])

    def test_skewed_and_mirrored_frame_rejected(self):
        xf = NS()
        geom = NS(GetStageMetersPerUnit=lambda stage:1., Xformable=lambda prim:xf)
        usd = NS(TimeCode=NS(Default=lambda:0))
        stage = NS(GetPrimAtPath=lambda path:xf)
        with patch.dict(sys.modules, {'pxr':NS(UsdGeom=geom,Usd=usd)}):
            for m in (np.diag([-1.,1.,1.,1.]), np.zeros((4,4)),
                      [[1.,.1,0.],[0.,1.,0.],[0.,0.,1.]]):
                xf.ComputeLocalToWorldTransform = lambda time:m
                with self.assertRaises(ValueError):
                    joint.effective_scale(stage,'child')

    def test_real_usd_writer_enables_only_complete_joint_and_rolls_back_on_error(self):
        calls = []
        class Writer:
            def CreateJointEnabledAttr(self, value):
                calls.append(('enabled',value))
                return NS(Set=lambda flag:calls.append(('enabled',flag)) is None)
            def CreateBody0Rel(self):
                return NS(SetTargets=lambda paths:calls.append(('parent',paths[0])))
            def CreateBody1Rel(self):
                return NS(SetTargets=lambda paths:calls.append(('child',paths[0])))
            def __getattr__(self,name):
                return lambda value:calls.append((name,value))
        bodies = {joint.TRAY:NS(p=[1.,2.,.174],r=[0.,0.,0.,1.]),
                  joint.APPLE+'/base_link':NS(p=[1.,2.,.180],r=[0.,0.,0.,1.])}
        dc = NS(get_rigid_body=lambda path:path,get_rigid_body_pose=lambda path:bodies[path])
        api = NS(acquire_dynamic_control_interface=lambda:dc,INVALID_HANDLE=-1)
        stage = NS(GetPrimAtPath=lambda path:NS(IsValid=lambda:False),RemovePrim=lambda p:calls.append(('removed',p)))
        writer = Writer()
        pxr = NS(Gf=NS(Vec3f=lambda *v:v, Quatf=lambda w,v:(w,v)), Sdf=NS(Path=str),
                 UsdPhysics=NS(FixedJoint=NS(Define=lambda stage,path:writer)))
        modules = {'omni.isaac.dynamic_control':NS(_dynamic_control=api),'pxr':pxr,
                   'omnigibson':NS(sim=NS(stage=stage))}
        with patch.dict(sys.modules,modules), patch.object(joint,'effective_scale',return_value=np.full(3,.75)):
            log = joint.bind(joint.TRAY)
            self.assertEqual(calls[0],('enabled',False))
            self.assertEqual(calls[-1],('enabled',True))
            np.testing.assert_allclose(dict(calls)['CreateLocalPos1Attr'], [0.,0.,-.008],atol=1.e-9)
            self.assertEqual(log['mode'],'basket_origin')
            writer.CreateLocalPos1Attr = lambda value: (_ for _ in ()).throw(RuntimeError('author error'))
            with self.assertRaises(RuntimeError):
                joint.bind(joint.TRAY)
            self.assertEqual(calls[-1], ('removed',joint.JOINT))
            self.assertEqual(calls.count(('enabled',True)), 1)


class WithdrawalTests(unittest.TestCase):
    def harness(self):
        h = Harness(name=DOG)
        h.agents_dict[UAV] = Agent()
        h.agents_dict[UAV].active = False
        h.aliengo_dog_stand_still = lambda name:None
        h.attach = lambda:None
        h.agent.position = np.array([1.797222,6.9982,.333426])
        tray = dict(position_m=[1.774554,7.,.174],apple_local_m=[0.,0.,.005],inside=True)
        sensor = NS(agents=h.agents_dict,owner=lambda:None,basket=lambda:tray)
        h.verifier = MeromVerifier(h, sensor)
        h.verifier.stage = 'released_in_tray'
        h.verifier.released_at = np.array(tray['apple_local_m'])
        return h

    def test_real_skill_moves_up_before_swing_and_keeps_waypoint(self):
        h = self.harness()
        start = h.agent.position.copy()
        path = []
        def step():
            p = h.agent.target[0]
            path.append((p.copy(),h.agent.position.copy(), h._waypoint_progress.get((DOG,'aliengo_arm'),0)))
            h.agent.step()
        args = move(DOG,'aliengo_arm',[2.109,7.,.619])
        command = ExecutionRunner(h,step).run(args)[DOG]
        self.assertTrue(command['success'],command)
        self.assertEqual(h.verifier.stage,'arm_clear')
        lift = POLICY['basket']['withdrawal_m']
        np.testing.assert_allclose(path[0][0],start+[0.,0.,lift])
        lateral = next(i for i, (target,_,_) in enumerate(path) if target[0]>2.)
        self.assertGreater(lateral,0)
        self.assertGreaterEqual(path[lateral][1][2]-start[2],lift-POLICY['arrival']['position_m'][1])
        self.assertTrue(all(k==0 for _,_,k in path[:lateral]))
        self.assertEqual(h.agent.gripper.target,1.)
        self.assertEqual(len(path),command['steps_used'])

    def test_failed_vertical_ik_halts_before_bind(self):
        h = self.harness()
        h.agent.reachable = False
        end = ExecutionRunner(h,h.agent.step).run(move(DOG,'aliengo_arm',[2.109,7.,.619]))[DOG]
        self.assertEqual(end['reason'],'ik_failed')
        self.assertEqual(h.verifier.stage,'released_in_tray')

    def test_bind_cannot_bypass_retreat(self):
        h = self.harness()
        h.begin_command = h.end_command = lambda *args:None
        with patch.object(h,BIND) as bind:
            end = ExecutionRunner(h,h.agent.step).run({UAV:[BIND,dict(attached_prim_path=joint.APPLE)]})[UAV]
        bind.assert_not_called()
        self.assertEqual(end['reason'],'prerequisite_unverified')
        self.assertEqual(end['steps_used'],0)
        self.assertFalse(end['info']['operation_started'])

    def test_no_post_budget_tuck(self):
        h = self.harness()
        runner = ExecutionRunner(h,h.agent.step,ExecutionPolicy(task_steps=1))
        end = runner.run(move(DOG,'aliengo_arm',[2.109,7.,.619]))[DOG]
        self.assertEqual(end['status'],'timeout')
        self.assertEqual(end['steps_used'],1)
        self.assertEqual(h.verifier.stage,'released_in_tray')


if __name__ == '__main__':
    unittest.main()
