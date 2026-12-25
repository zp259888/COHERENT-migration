"""Separate authored USD/model poses from simulated PhysX observations."""
import ast
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from physical_agent_pose import read_body_pose, write_root_pose


class Physics:
    def __init__(self):
        self.poses={1:([1.77455437,7.81616163,.4],[0,0,0,1]),
                    2:([1.97455418,7.81616163,.46],[0,0,0,1]),
                    3:([2.41203809,7.86503601,.42356798],[0,0,0,1])}
        self.velocities=[]
        self.writes=[]
        self.reject=False
    def get_rigid_body_pose(self,handle):
        p,q=self.poses[handle]
        return types.SimpleNamespace(p=np.array(p),r=np.array(q))
    def find_articulation_body(self,handle,name):
        return {'trunk':1,'link00':2,'gripperStator':3}.get(name,0)
    def get_rigid_body(self,path):
        return {'/World/aliengo_0/link00':2, '/World/aliengo_0/gripperStator':3}.get(path,0)
    def wake_up_articulation(self,handle): pass
    def set_rigid_body_pose(self,root,pose):
        if self.reject:return False
        old=self.get_rigid_body_pose(root)
        rotation=R.from_quat(pose.r)*R.from_quat(old.r).inv()
        # A rigid articulation-root transform in this deterministic model moves
        # every linked body. The USD parent remains independently unchanged.
        for handle,(p,q) in list(self.poses.items()):
            self.poses[handle]=((rotation.apply(np.array(p)-old.p)+pose.p).tolist(),
                               (rotation*R.from_quat(q)).as_quat().tolist())
        self.writes.append((root,pose))
        return True
    def set_rigid_body_linear_velocity(self,handle,v):self.velocities.append(np.asarray(v))
    def set_rigid_body_angular_velocity(self,handle,v):self.velocities.append(np.asarray(v))


def real_agent_methods():
    tree=ast.parse((ROOT/'agents/aliengo_agent.py').read_text(encoding='utf-8'))
    names={'_physics_link_pose','get_curr_position_orientation','set_curr_position_orientation',
           'get_arm_base_position_orientation','get_ee_position_orientation','get_ee_fk_position_orientation'}
    nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
    transform=lambda p,q:types.SimpleNamespace(p=np.array(p),r=np.array(q))
    ns=dict(np=np,R=R,read_body_pose=read_body_pose,write_root_pose=write_root_pose,
            omni_dc=types.SimpleNamespace(INVALID_HANDLE=0,Transform=transform))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'real-agent-methods','exec'),ns)
    cls=type('LiveAgent',(),{name:ns[name] for name in names})
    agent=cls();agent._dc_interface=Physics();agent._handle=100;agent._root_handle=1
    agent.prim_path='/World/aliengo_0'
    agent.arm_link_names=['link00'];agent.eef_link_names='gripperStator'
    agent.check_dc_interface=lambda:None
    # Access to authored parent would fail: native methods must not depend on it.
    agent.usd_parent_position=np.array([1.77455437,7.81616163,.4])
    return agent


class PoseTests(unittest.TestCase):
    def test_usd_parent_movement_does_not_prove_physical_arrival(self):
        agent=real_agent_methods()
        agent.usd_parent_position[:]=[2.94624996,7.36940002,.4]
        position,_=agent.get_curr_position_orientation()
        np.testing.assert_allclose(position,[1.77455437,7.81616163,.4])

    def test_root_command_moves_live_body_without_authoring_parent(self):
        agent=real_agent_methods();before=agent.usd_parent_position.copy()
        agent.set_curr_position_orientation([2.94624996,7.36940002,.4],[1,0,0,0])
        np.testing.assert_allclose(agent.get_curr_position_orientation()[0],[2.94624996,7.36940002,.4])
        np.testing.assert_allclose(agent.usd_parent_position,before)
        self.assertEqual(len(agent._dc_interface.writes),1)

    def test_user_log_offset_disappears_when_live_articulation_is_moved(self):
        agent=real_agent_methods()
        old=agent.get_ee_position_orientation()[0]
        goal=np.array([3.58373395,7.41827457,.42356798])
        self.assertGreater(np.linalg.norm(goal-old),1.2)
        agent.set_curr_position_orientation([2.94624996,7.36940002,.4],[1,0,0,0])
        np.testing.assert_allclose(agent.get_ee_position_orientation()[0],goal,atol=1e-6)

    def test_arm_base_is_read_from_physics(self):
        agent=real_agent_methods()
        agent._dc_interface.poses[2]=([9,8,7],[0,0,0,1])
        np.testing.assert_equal(agent.get_arm_base_position_orientation()[0],[9,8,7])

    def test_fk_at_target_cannot_replace_live_gripper_observation(self):
        agent=real_agent_methods()
        agent.get_ee_fk_position_orientation=lambda:(np.array([3.5837,7.4183,.4236]),np.array([1,0,0,0]))
        actual,_=agent.get_ee_position_orientation()
        self.assertGreater(np.linalg.norm(actual-agent.get_ee_fk_position_orientation()[0]),1.2)

    def test_quaternion_conversion_and_rotation(self):
        agent=real_agent_methods()
        agent.set_curr_position_orientation([2,3,.4],[np.sqrt(.5),0,0,np.sqrt(.5)])
        p,q=agent.get_curr_position_orientation()
        np.testing.assert_allclose(p,[2,3,.4])
        np.testing.assert_allclose(q,[np.sqrt(.5),0,0,np.sqrt(.5)],atol=1e-12)

    def test_native_rejection_is_error(self):
        agent=real_agent_methods();agent._dc_interface.reject=True
        with self.assertRaisesRegex(RuntimeError,'rejected'):
            agent.set_curr_position_orientation([2,3,.4],[1,0,0,0])

    def test_missing_body_has_no_usd_fallback(self):
        agent=real_agent_methods();agent._root_handle=0
        with self.assertRaisesRegex(ValueError,'unavailable'):
            agent.get_curr_position_orientation()

    def test_invalid_command_does_not_reach_physics(self):
        agent=real_agent_methods()
        with self.assertRaises(ValueError):
            agent.set_curr_position_orientation([float('nan'),0,0],[1,0,0,0])
        self.assertEqual(agent._dc_interface.writes,[])

    def test_quadrotor_same_interface_reads_and_writes_live_root(self):
        tree=ast.parse((ROOT/'agents/quadrotor_agent.py').read_text(encoding='utf-8'))
        names={'get_curr_position_orientation','set_curr_position_orientation'}
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
        ns=dict(np=np,read_body_pose=read_body_pose,write_root_pose=write_root_pose,
                omni_dc=types.SimpleNamespace(INVALID_HANDLE=0,
                    Transform=lambda p,q:types.SimpleNamespace(p=np.array(p),r=np.array(q))))
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'real-quadrotor-methods','exec'),ns)
        agent=real_agent_methods()
        ns['set_curr_position_orientation'](agent,[4,5,1.5],[1,0,0,0])
        np.testing.assert_allclose(ns['get_curr_position_orientation'](agent)[0],[4,5,1.5])

    def test_franka_reads_hand_and_applies_lula_tcp_in_local_frame(self):
        tree = ast.parse((ROOT/'agents/franka_agent.py').read_text(encoding='utf-8'))
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                      and n.name == 'get_ee_position_orientation')
        ns = dict(np=np, R=R)
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'franka-tcp', 'exec'), ns)
        physics = Physics()
        physics.poses[1] = ([1., 2., 3.], R.from_euler('x', 90, degrees=True).as_quat())
        physics.get_rigid_body = lambda path: 1 if path == '/World/franka_0/panda_hand' else 0
        api = types.SimpleNamespace(INVALID_HANDLE=0, acquire_dynamic_control_interface=lambda: physics)
        module = types.SimpleNamespace(_dynamic_control=api)
        with patch.dict(sys.modules, {'omni.isaac.dynamic_control': module}):
            p, q = ns[method.name](types.SimpleNamespace(prim_path='/World/franka_0'))
        np.testing.assert_allclose(p, [1., 1.9, 3.])
        rot = R.from_quat(q[[1,2,3,0]])
        np.testing.assert_allclose(rot.apply([1.,0.,0.]), [-1.,0.,0.], atol=1e-12)
        np.testing.assert_allclose(rot.apply([0.,0.,1.]), [0.,-1.,0.], atol=1e-12)

    def test_franka_waits_for_both_open_joints(self):
        tree = ast.parse((ROOT/'agents/franka_agent.py').read_text(encoding='utf-8'))
        method = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)
                      and n.name=='is_gripper_fully_opened')
        ns = dict(np=np, get_stage_units=lambda:1.)
        exec(compile(ast.Module(body=[method],type_ignores=[]),'franka-open','exec'),ns)
        gripper = types.SimpleNamespace(joint_opened_positions=np.full(2,.04))
        agent = types.SimpleNamespace(gripper=gripper)
        for q,ok in [([.04,.0366],False),([.037,.04],False),([.039,.0395],True)]:
            gripper.get_joint_positions=lambda:np.asarray(q)
            self.assertEqual(ns[method.name](agent),ok)


if __name__=='__main__':unittest.main()
