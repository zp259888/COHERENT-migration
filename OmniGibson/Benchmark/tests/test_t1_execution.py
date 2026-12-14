"""Offline integration tests: real SkillSet methods, deterministic stepped plant.

No Isaac imports or GPU claims. Only hardware/physics observations are doubled.
"""
import ast
import math
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from execution_runtime import ExecutionPolicy, ExecutionRunner
from t1_skills import T1SkillMixin


def definitions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


NS = definitions(ROOT/'haskillset.py', ['DistanceSet', 'SkillSet'],
                 dict(np=np, math=math, R=R, T1SkillMixin=T1SkillMixin))
SkillSet = NS['SkillSet']


class Gripper:
    def __init__(self):
        self.position = 0.0
        self.target = 0.0
    def open(self): self.target = 1.0
    def close(self): self.target = 0.0
    def get_joint_positions(self): return np.array([self.position])
    def step(self): self.position += np.clip(self.target-self.position, -0.2, 0.2)


class Agent:
    def __init__(self, frozen=False, reachable=True):
        self.position = np.zeros(3)
        self.base_position = np.zeros(3)
        self.orientation = np.array([1., 0., 0., 0.])
        self.target = None
        self.gripper = Gripper()
        self.attached_prim_list = []
        self.attach_count = self.detach_count = self.control_count = 0
        self.frozen, self.reachable = frozen, reachable
        self._ik_solver = self
        self.object_position = np.array([0.15, 0., 0.])
        self.contact = True
        self.object_follows = True
        self.active = True
        self.default_begin_to_move_height = 0.
    def compute_inverse_kinematics(self, target_position, target_orientation, position_tolerance=None):
        return (np.asarray(target_position).copy(), np.asarray(target_orientation).copy()), self.reachable
    def apply_action(self, action):
        self.target = action
        self.control_count += 1
    def get_ee_position_orientation(self): return self.position.copy(), self.orientation.copy()
    def get_curr_position_orientation(self): return self.base_position.copy(), self.orientation.copy()
    def get_joint_positions(self): return np.concatenate([self.position, [self.gripper.position]])
    def set_curr_position_orientation(self, position, orientation):
        self.base_position, self.orientation = np.array(position), np.array(orientation)
    def get_arm_base_position_orientation(self): return np.zeros(3), self.orientation.copy()
    def get_kinematics_solver(self): return self
    def set_robot_base_pose(self, *args): pass
    def is_gripper_fully_opened(self): return self.gripper.position >= 0.99
    def attach(self): pass
    def set_attach_prim(self, path):
        self.attached_prim_list = [path, path+'/base_link']
        self.attach_count += 1
    def detach(self):
        self.attached_prim_list = []
        self.detach_count += 1
    def step(self):
        self.gripper.step()
        if self.target is not None and not self.frozen:
            goal, orientation = self.target
            self.position += np.clip(goal-self.position, -0.02, 0.02)
            self.orientation = orientation.copy()
        if self.attached_prim_list and self.object_follows:
            self.object_position = self.position.copy()


class Harness(SkillSet):
    def __init__(self, agent=None, name='franka_0'):
        NS['DistanceSet'].__init__(self)
        self.agent = agent or Agent()
        self.agents_dict = {name: self.agent}
        self.agents_memory_dict = {name: dict(prev_gripper_position=None, arm_base_pos=None,
                                             arm_base_quat_first=None, stand_still_pos=None,
                                             stand_still_quat_first=None, prev_ee_pos=None,
                                             prev_ee_quat_first=None)}
        self.agents_waypoint_dict = {name: {}}
        self._init_execution()
        self.holds = []
        self.franka_name_list = [name] if 'franka' in name else []
        self.aliengo_name_list = [name] if 'aliengo' in name else []
        self.quadrotor_name_list = []
    def hold_agent(self, name): self.holds.append(name)
    def _prepare_grasp_target(self, path): pass
    def _grasp_observation(self, name, path):
        return self.agent.object_position.copy(), self.agent.position.copy(), self.agent.contact
    def spin(self, agent_name): return False, False, {'phase': 'blocked'}
    def explode(self, agent_name): raise ValueError('injected failure')
    def instant(self, agent_name): return True, True, {'phase': 'done'}


def move(name='franka_0', kind='franka', target=None):
    return {name: [kind+'_move_with_waypoints', dict(agent_name=name,
                waypoint_pos=[target or [0.15, 0., 0.]],
                waypoint_ori=[[1., 0., 0., 0.]], waypoint_ind=0)]}


def pick(name='franka_0', kind='franka', path='/World/apple'):
    result = move(name, kind)
    result[name][0] = kind+'_pick'
    result[name][1]['attached_prim_path'] = path
    return result


class ExecutionTests(unittest.TestCase):
    def runner(self, skill=None, **kw):
        skill = skill or Harness()
        self.events = []
        return ExecutionRunner(skill, skill.agent.step,
                               ExecutionPolicy(**dict(dict(skill_steps=100, task_steps=500,
                                                           stall_steps=30), **kw)), self.events.append)

    def test_single_waypoint_moves_before_success(self):
        runner = self.runner()
        result = runner.run(move())['franka_0']
        self.assertTrue(result['success'])
        self.assertGreater(runner.skillset.agent.control_count, 1)
        self.assertGreater(runner.skillset.agent.position[0], 0.12)
        self.assertGreater(result['info']['skill_steps_used'], 1)

    def test_direct_nonzero_start_rejected_not_silent_success(self):
        h = Harness()
        done, success, info = h.franka_move_with_waypoints('franka_0', [[1,0,0]], [[1,0,0,0]], 1)
        self.assertTrue(done)
        self.assertFalse(success)
        self.assertEqual(info['reason'], 'invalid_waypoint_index')

    def test_multi_waypoint_all_executed(self):
        command = move()
        command['franka_0'][1].update(waypoint_pos=[[0.15,0,0],[0.3,0,0]],
                                     waypoint_ori=[[1,0,0,0]]*2)
        runner = self.runner()
        result = runner.run(command)['franka_0']
        self.assertTrue(result['success'])
        self.assertEqual(result['info']['waypoint_ind'], 2)
        self.assertGreater(runner.skillset.agent.position[0], 0.27)

    def test_ik_unreachable_fails(self):
        runner = self.runner(Harness(Agent(reachable=False)))
        result = runner.run(move())['franka_0']
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['errorFlag'], 0)

    def test_frozen_plant_is_not_success_and_stalls(self):
        runner = self.runner(Harness(Agent(frozen=True)), stall_steps=4)
        result = runner.run(move())['franka_0']
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['limit_source'], 'skill_no_progress')
        self.assertLessEqual(runner.task_steps, 5)

    def test_aliengo_stagnation_not_arrival(self):
        runner = self.runner(Harness(Agent(frozen=True), 'aliengo_0'), stall_steps=3)
        result = runner.run(move('aliengo_0', 'aliengo_arm'))['aliengo_0']
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['reason'], 'no_progress')

    def test_skill_budget_exact_limit(self):
        runner = self.runner(skill_steps=3)
        result = runner.run({'franka_0': ['spin', {}]})['franka_0']
        self.assertEqual(result['info']['limit_source'], 'skill_budget')
        self.assertEqual(result['info']['status'], 'timeout')
        self.assertEqual(result['info']['skill_steps_used'], 3)

    def test_global_budget_accumulates_across_batches(self):
        runner = self.runner(task_steps=3)
        runner.run({'franka_0':['instant',{}]})
        result = runner.run({'franka_0':['spin',{}]})['franka_0']
        self.assertEqual(result['info']['limit_source'], 'global_task_budget')
        self.assertEqual(result['info']['task_steps_used'], 3)
        self.assertEqual(result['info']['skill_steps_used'], 2)
        self.assertEqual(runner.run(move())['franka_0']['info']['skill_steps_used'], 0)

    def test_global_budget_wins_tie(self):
        runner = self.runner(skill_steps=2, task_steps=2)
        result = runner.run({'franka_0':['spin',{}]})['franka_0']
        self.assertEqual(result['info']['limit_source'], 'global_task_budget')

    def test_exception_is_terminal_and_recorded(self):
        runner = self.runner()
        result = runner.run({'franka_0':['explode',{}]})['franka_0']
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['reason'], 'skill_exception')
        self.assertEqual(len(self.events), 1)
        self.assertIn('franka_0', runner.skillset.holds)

    def test_physics_exception_is_terminal(self):
        runner = self.runner()
        runner.step = lambda: (_ for _ in ()).throw(RuntimeError('physics'))
        self.assertEqual(runner.run(move())['franka_0']['info']['reason'], 'physics_step_exception')

    def test_missing_target_not_success(self):
        self.assertFalse(self.runner().run(pick(path=None))['franka_0']['success'])

    def test_empty_grasp_no_contact_no_attachment(self):
        h=Harness();h.agent.contact=False
        result=self.runner(h).run(pick())['franka_0']
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['reason'], 'empty_grasp_or_missing_contact')
        self.assertEqual(h.agent.attach_count, 0)
        self.assertEqual(result['info']['contact_verification_frames'],10)
        self.assertFalse(result['info']['grasp_evidence']['both_fingers_contact'])

    def test_contact_waits_for_post_close_physics_samples(self):
        h=Harness()
        original=h._grasp_observation
        def observe(name,path):
            state=h._pick_states[name]
            position,ee,_=original(name,path)
            contacts=state['phase']=='contact_check' and state.get('contact_frames',0)>=3
            return position,ee,contacts
        h._grasp_observation=observe
        result=self.runner(h).run(pick())['franka_0']
        self.assertTrue(result['success'])
        self.assertEqual(h.agent.attach_count,1)

    def test_single_transient_contact_does_not_attach(self):
        h=Harness()
        original=h._grasp_observation
        def observe(name,path):
            state=h._pick_states[name]
            position,ee,_=original(name,path)
            contacts=state['phase']=='contact_check' and state.get('contact_frames',0)==2
            return position,ee,contacts
        h._grasp_observation=observe
        result=self.runner(h).run(pick())['franka_0']
        self.assertFalse(result['success'])
        self.assertEqual(h.agent.attach_count,0)
        self.assertEqual(result['info']['contact_verification_frames'],10)

    def test_gripper_open_does_not_complete_pick(self):
        h=Harness();h.agent.gripper.position=1.
        done, success, info=h.franka_pick('franka_0','/World/apple',[[.15,0,0]],[[1,0,0,0]],0)
        self.assertFalse(done)
        self.assertFalse(success)
        self.assertEqual(h._pick_states['franka_0']['phase'],'approach')

    def test_successful_pick_requires_lift_and_five_frames(self):
        runner=self.runner()
        result=runner.run(pick())['franka_0']
        self.assertTrue(result['success'])
        self.assertEqual(result['info']['phase'],'verify')
        self.assertEqual(result['info']['verification_frames'],5)
        self.assertEqual(runner.skillset.agent.attach_count,1)

    def test_attachment_without_actual_object_lift_fails(self):
        h=Harness();h.agent.object_follows=False
        result=self.runner(h).run(pick())['franka_0']
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['reason'],'grasp_lift_verification_failed')
        self.assertEqual(h.agent.detach_count,1)

    def test_aliengo_pick_state_machine(self):
        h=Harness(name='aliengo_0')
        self.assertTrue(self.runner(h).run(pick('aliengo_0','aliengo_arm'))['aliengo_0']['success'])

    def test_invalid_waypoints_rejected(self):
        for positions in ([], [[float('nan'),0,0]], [[0,0]]):
            h=Harness()
            done,success,info=h.franka_move_with_waypoints('franka_0',positions,[[1,0,0,0]],0)
            self.assertTrue(done);self.assertFalse(success)

    def test_initialization_is_bounded(self):
        h=Harness();h.execution_policy=ExecutionPolicy(initialization_steps=3)
        fake=types.SimpleNamespace(sim=types.SimpleNamespace(step=h.agent.step))
        with patch.dict(sys.modules, {'omnigibson':fake}):
            with self.assertRaisesRegex(RuntimeError,'initialization_budget'):
                h._initialization_skill('franka_0',h.spin)

    def test_nonfinite_progress_is_failure(self):
        h=Harness();h.progress_sample=lambda _: [float('nan')]
        self.assertEqual(self.runner(h).run({'franka_0':['spin',{}]})['franka_0']['info']['reason'],
                         'progress_observation_failed')

    def test_legacy_reset_starts_new_command(self):
        h=Harness();runner=self.runner(h)
        self.assertTrue(runner.run(move())['franka_0']['success'])
        h._waypoint_progress[('franka_0','franka')]=1
        h.reset_franka_waypoint_ind('franka_0')
        result=h.franka_move_with_waypoints('franka_0',[[.3,0,0]],[[1,0,0,0]],0)
        self.assertFalse(result[0])

    def test_independent_batch_member_can_finish_after_other_fails(self):
        h=Harness();h.agents_dict['franka_1']=h.agent
        h.agents_memory_dict['franka_1']=dict(h.agents_memory_dict['franka_0'])
        result=self.runner(h).run({'franka_0':['explode',{}],'franka_1':['instant',{}]})
        self.assertFalse(result['franka_0']['success'])
        self.assertTrue(result['franka_1']['success'])

    def test_pick_timeout_cleans_up_its_attachment(self):
        h=Harness()
        original=h._grasp_observation
        def observe(name,path):
            value=original(name,path)
            if h._pick_states[name]['phase']=='lift':
                h.agent.frozen=True
            return value
        h._grasp_observation=observe
        result=self.runner(h,skill_steps=100,stall_steps=3).run(pick())['franka_0']
        self.assertFalse(result['success'])
        self.assertEqual(result['info']['limit_source'],'skill_no_progress')
        self.assertEqual(h.agent.attach_count,1)
        self.assertEqual(h.agent.detach_count,1)


class Fields:
    def __init__(self):
        self.message_kind=''
        for name in ('franka_0','aliengo_0','quadrotor_0'):
            setattr(self,name,types.SimpleNamespace(has_result=False,success=False,info='',has_func=False))


PUBLISHER=ROOT/'ros2_hademo_ws/src/hademo_nodes/hademo_nodes/action_publisher.py'
BRIDGE=ROOT/'ros2_hademo_ws/src/hademo_nodes/hademo_nodes/sim_bridge.py'


class ProtocolTests(unittest.TestCase):
    def publisher_class(self):
        tree=ast.parse(PUBLISHER.read_text(encoding='utf-8'))
        # Keep real methods but replace only ROS Node base with object.
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name!='Translator')
        node.bases=[ast.Name(id='object',ctx=ast.Load())]
        ast.fix_missing_locations(node)
        namespace=dict(Result=Fields,np=np,Action=Fields,
                       Args=types.SimpleNamespace,FuncAndArgs=types.SimpleNamespace,
                       Float64MultiArray=types.SimpleNamespace)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(PUBLISHER),'exec'),namespace)
        return namespace[node.name]

    def test_socket_result_keeps_budget_reason(self):
        import ros2_transport
        transport=ros2_transport.SocketActionTransport.__new__(ros2_transport.SocketActionTransport)
        transport._lock=threading.Lock();transport._next_step_action={'active':True}
        sent=[];transport._send=sent.append
        payload={'franka_0':{'has_result':True,'success':False,
                            'info':{'limit_source':'global_task_budget'}}}
        transport.publish_feedback_result(payload)
        self.assertEqual(sent,[dict(type='result',results=payload)])
        self.assertIsNone(transport._next_step_action)

    def test_result_bridge_preserves_failure(self):
        import json
        namespace=definitions(BRIDGE,['result_from_dict'],dict(Result=Fields,json=json,
                              AGENT_FIELDS=('franka_0',)))
        msg=namespace['result_from_dict'](dict(type='result',results={
            'franka_0':dict(has_result=True,success=False,info=dict(limit_source='skill_budget'))}))
        self.assertEqual(msg.message_kind,'result')
        self.assertTrue(msg.franka_0.has_result)
        self.assertFalse(msg.franka_0.success)
        self.assertEqual(json.loads(msg.franka_0.info)['limit_source'],'skill_budget')

    def test_failed_callback_does_not_pop_or_publish(self):
        cls=self.publisher_class();obj=cls.__new__(cls)
        obj.halted=False;obj.warmup=False
        obj.sim_action_list=[{'franka_0':['pick',{}]}]
        obj.get_logger=lambda:types.SimpleNamespace(error=lambda _:None)
        obj._pub=types.SimpleNamespace(publish=lambda _:self.fail('published successor'))
        msg=Fields();msg.message_kind='result';msg.franka_0.has_result=True
        obj.callback(msg)
        self.assertTrue(obj.halted)
        self.assertEqual(len(obj.sim_action_list),1)

    def test_incomplete_result_rejected(self):
        cls=self.publisher_class();obj=cls.__new__(cls)
        obj.sim_action_list=[{'franka_0':['pick',{}],'aliengo_0':['move',{}]}]
        msg=Fields();msg.franka_0.has_result=msg.franka_0.success=True
        self.assertFalse(obj.check_success_from_result_msg(msg))

    def test_encode_decode_and_execute_single_waypoint(self):
        cls=self.publisher_class();obj=cls.__new__(cls)
        obj.task=types.SimpleNamespace(agent_name_list=['franka_0'])
        command=move()
        message=obj.encode_to_action_msg(command)
        self.assertEqual(message.franka_0.args.waypoint_ind,0)
        namespace=definitions(BRIDGE,['action_to_dict'],dict(AGENT_FIELDS=('franka_0',)))
        decoded=namespace['action_to_dict'](message)
        decoded['franka_0'][1]['waypoint_pos']=np.asarray(decoded['franka_0'][1]['waypoint_pos']).reshape(-1,3)
        decoded['franka_0'][1]['waypoint_ori']=np.asarray(decoded['franka_0'][1]['waypoint_ori']).reshape(-1,4)
        h=Harness();runner=ExecutionRunner(h,h.agent.step)
        self.assertTrue(runner.run(decoded)['franka_0']['success'])
        self.assertGreater(h.agent.position[0],.12)

    def test_ready_reconnect_cannot_advance_plan(self):
        cls=self.publisher_class();obj=cls.__new__(cls)
        obj.halted=False;obj.warmup=False;obj.sim_action_list=[{'franka_0':['pick',{}]}]
        obj.get_logger=lambda:types.SimpleNamespace(error=lambda _:None)
        msg=Fields();msg.message_kind='ready'
        obj.callback(msg)
        self.assertTrue(obj.halted)
        self.assertEqual(len(obj.sim_action_list),1)

    def test_translator_pathplanning_zero_based(self):
        namespace=definitions(PUBLISHER,['Translator'],dict(np=np))
        translator=namespace['Translator'].__new__(namespace['Translator'])
        action=translator.pathplanning([0]*7,[.15,0,0,0,0,0,1])
        self.assertEqual(action['waypoint_ind'],0)
        h=Harness()
        self.assertTrue(ExecutionRunner(h,h.agent.step).run({'franka_0':
            ['franka_move_with_waypoints',action]})['franka_0']['success'])


class ObservationTests(unittest.TestCase):
    def test_end_command_holds_current_aliengo_pose_not_old_anchor(self):
        h=Harness(name='aliengo_0')
        h.agent.base_position=np.array([2.94625,7.3694,.4])
        h.agents_memory_dict['aliengo_0']['stand_still_pos']=np.array([1.77455,7.81616,.4])
        h.agents_memory_dict['aliengo_0']['stand_still_quat_first']=np.array([1.,0,0,0])
        h.hold_agent=types.MethodType(T1SkillMixin.hold_agent,h)
        module=types.SimpleNamespace(ArticulationAction=lambda **args:types.SimpleNamespace(**args))
        with patch.dict(sys.modules,{'omni.isaac.core.utils.types':module}):
            h.end_command('aliengo_0',True)
        np.testing.assert_allclose(h.agent.base_position,[2.94625,7.3694,.4])
        np.testing.assert_allclose(h.agents_memory_dict['aliengo_0']['stand_still_pos'],h.agent.base_position)

    def test_native_hold_across_gait_and_locomotion_does_not_undo_arrival(self):
        h=Harness(name='aliengo_0')
        h.agent.base_position=np.array([1.77455,7.81616,.4])
        h.agent.default_begin_to_move_height=.4
        h.agent.dog_stand_begin_to_move=lambda:None
        h._default_aliengo_delta_pos=.04
        h._default_aliengo_delta_turn=.1
        h.hold_agent=types.MethodType(T1SkillMixin.hold_agent,h)
        original_apply=h.agent.apply_action
        h.agent.apply_action=lambda action:original_apply(action) if isinstance(action,tuple) else None
        module=types.SimpleNamespace(ArticulationAction=lambda **args:types.SimpleNamespace(**args))
        yaw=lambda q:R.from_quat([q[1],q[2],q[3],q[0]]).as_euler('xyz')
        quaternion=lambda e:R.from_euler('xyz',e).as_quat()[[3,0,1,2]]
        runner=ExecutionRunner(h,h.agent.step,ExecutionPolicy(skill_steps=100,task_steps=200))
        with patch.dict(sys.modules,{'omni.isaac.core.utils.types':module}), \
             patch.dict(NS,{'get_xyz_euler_from_quaternion':yaw,'get_quaternion_from_euler':quaternion}):
            self.assertTrue(runner.run({'aliengo_0':['aliengo_dog_stand_begin_to_move',{}]})['aliengo_0']['success'])
            result=runner.run(move('aliengo_0','aliengo_dog',[2.94625,7.3694,.4]))['aliengo_0']
        self.assertTrue(result['success'])
        np.testing.assert_allclose(h.agent.base_position,[2.94625,7.3694,.4])
        np.testing.assert_allclose(h.agents_memory_dict['aliengo_0']['stand_still_pos'],h.agent.base_position)

    def test_failed_command_holds_current_aliengo_pose(self):
        h=Harness(name='aliengo_0')
        h.agent.base_position=np.array([2.,3.,.4])
        h.agents_memory_dict['aliengo_0']['stand_still_pos']=np.zeros(3)
        h.end_command('aliengo_0',False)
        np.testing.assert_allclose(h.agents_memory_dict['aliengo_0']['stand_still_pos'],[2.,3.,.4])

    def test_quadrotor_end_command_reanchors_hover_at_current_state(self):
        h=Harness(name='quadrotor_0')
        h.agent.base_position = np.array([1.,2.,1.5])
        h.agents_memory_dict['quadrotor_0']['hover_state']=(np.zeros(3),np.ones(4))
        held=[]
        h.agent.set_flight_target=lambda p,q:held.append(p.copy())
        h.hold_agent=types.MethodType(T1SkillMixin.hold_agent,h)
        with patch.dict(NS,get_xyz_euler_from_quaternion=lambda q:[0,0,0],
                        get_quaternion_from_euler=lambda v:[1,0,0,0]):
            h.end_command('quadrotor_0',True)
        np.testing.assert_allclose(held[-1],h.agent.base_position)

    def test_new_command_invalidates_cached_arm_base(self):
        h=Harness(name='aliengo_0')
        h.agents_memory_dict['aliengo_0']['arm_base_pos']=np.ones(3)
        h.begin_command('aliengo_0')
        self.assertIsNone(h.agents_memory_dict['aliengo_0']['arm_base_pos'])

    def test_aliengo_fk_getter_refreshes_world_base_every_read(self):
        path=ROOT/'agents/aliengo_agent.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='get_ee_fk_position_orientation')
        ns={'np':np,'R':R}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
        base=[np.array([1.,2.,.4])];stored=[np.zeros(3)]
        solver=types.SimpleNamespace()
        solver.get_kinematics_solver=lambda:solver
        solver.set_robot_base_pose=lambda p,q:stored.__setitem__(0,p.copy())
        solver.compute_end_effector_pose=lambda:(stored[0]+np.array([.038,0,.16]),np.eye(3))
        agent=types.SimpleNamespace(_ik_solver=solver,get_arm_base_position_orientation=lambda:(base[0],np.array([1.,0,0,0])))
        np.testing.assert_allclose(ns['get_ee_fk_position_orientation'](agent)[0],[1.038,2.,.56])
        base[0]=np.array([2.94625,7.3694,.46])
        np.testing.assert_allclose(ns['get_ee_fk_position_orientation'](agent)[0],[2.98425,7.3694,.62])

    def modules(self, contacts, position):
        link=types.SimpleNamespace(contact_list=lambda:contacts)
        obj=types.SimpleNamespace(prim_path='/World/apple',links={'base_link':link})
        og=types.SimpleNamespace(sim=types.SimpleNamespace(scene=types.SimpleNamespace(
            object_registry=lambda *args:obj)))
        dc=types.SimpleNamespace(get_rigid_body=lambda path:1,
             get_rigid_body_pose=lambda handle:types.SimpleNamespace(p=position))
        dynamic=types.SimpleNamespace(_dynamic_control=types.SimpleNamespace(
            acquire_dynamic_control_interface=lambda:dc,INVALID_HANDLE=0))
        return {'omnigibson':og,'omni.isaac.dynamic_control':dynamic}

    def test_native_adapter_requires_both_finger_contacts(self):
        h=Harness();h.agent.prim_path='/World/franka_0'
        contacts=[types.SimpleNamespace(body0='/World/apple/base_link',
                  body1='/World/franka_0/'+finger) for finger in ['panda_leftfinger','panda_rightfinger']]
        with patch.dict(sys.modules,self.modules(contacts,[.1,0,0])):
            position,ee,touching=T1SkillMixin._grasp_observation(h,'franka_0','/World/apple')
            self.assertTrue(touching)
            self.assertEqual(position.tolist(),[.1,0,0])
            evidence=h._last_grasp_evidence['franka_0']
            self.assertEqual(evidence['touching_fingers'],['panda_leftfinger','panda_rightfinger'])
            self.assertEqual(len(evidence['contact_pairs']),2)
            self.assertIn('gripper_joint_positions',evidence)
        with patch.dict(sys.modules,self.modules(contacts[:1],[.1,0,0])):
            self.assertFalse(T1SkillMixin._grasp_observation(h,'franka_0','/World/apple')[2])

    def test_unrelated_robot_contact_not_grasp(self):
        h=Harness();h.agent.prim_path='/World/franka_0'
        contacts=[types.SimpleNamespace(body0='/World/apple/base_link',
                  body1='/World/franka_1/'+finger) for finger in ['panda_leftfinger','panda_rightfinger']]
        with patch.dict(sys.modules,self.modules(contacts,[.1,0,0])):
            self.assertFalse(T1SkillMixin._grasp_observation(h,'franka_0','/World/apple')[2])

    def test_nonfinite_rigid_pose_rejected(self):
        h=Harness();h.agent.prim_path='/World/franka_0'
        with patch.dict(sys.modules,self.modules([], [float('nan'),0,0])):
            with self.assertRaisesRegex(ValueError,'Invalid grasp observation'):
                T1SkillMixin._grasp_observation(h,'franka_0','/World/apple')

    def test_hold_replaces_pending_joint_target(self):
        h=Harness()
        module=types.SimpleNamespace(ArticulationAction=lambda **args:types.SimpleNamespace(**args))
        with patch.dict(sys.modules,{'omni.isaac.core.utils.types':module}):
            T1SkillMixin.hold_agent(h,'franka_0')
        np.testing.assert_equal(h.agent.target.joint_positions,h.agent.get_joint_positions())
        np.testing.assert_equal(h.agent.target.joint_velocities,np.zeros(4))


if __name__ == '__main__':
    unittest.main()
