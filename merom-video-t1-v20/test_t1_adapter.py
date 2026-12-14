"""Offline container adapter checks; no Docker/GPU/ROS execution."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get('COHERENT_TEST_REPO', str(HERE.parents[1]/'source-snapshot/t1-v20')))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO/'OmniGibson/Benchmark/tests'))
from test_t1_execution import Harness, Agent, move, pick
from execution_runtime import ExecutionRunner, ExecutionPolicy
from t1_adapter import run_batch, StepGuard, SkillFailure, expected_budget_case, motion_sample, live_target_state


class AdapterTests(unittest.TestCase):
    def test_live_target_replaces_stale_parent_pose_from_user_log(self):
        old=[3.5979461669921875,7.3694,.43435,0,0,0,1]
        live=[3.583745002746582,7.418276309967041,.4235953986644745]
        state={'apple':old,'aliengo':[1,2,3,0,0,0,1]}
        updated=live_target_state(state,'apple',dict(valid=True,position_m=live,
                                  quaternion_xyzw=[0,0,0,1]),1.)
        self.assertEqual(updated['apple'][:3],live)
        self.assertEqual(state['apple'],old)
        self.assertEqual(updated['aliengo'],state['aliengo'])

    def test_live_target_converts_meters_to_stage_units(self):
        result=live_target_state({'apple':[0]*7},'apple',dict(valid=True,
                      position_m=[1,2,3],quaternion_xyzw=[0,0,0,1]),.01)
        self.assertEqual(result['apple'][:3],[100,200,300])

    def test_missing_live_target_does_not_fall_back_to_parent(self):
        with self.assertRaisesRegex(ValueError,'unavailable'):
            live_target_state({'apple':[1,2,3,0,0,0,1]},'apple',dict(valid=False,error='no body'),1.)

    def test_invalid_live_pose_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Invalid live target pose'):
            live_target_state({'apple':[0]*7},'apple',dict(valid=True,
                        position_m=[float('nan'),0,0],quaternion_xyzw=[0,0,0,1]),1.)

    def test_world_state_passes_live_apple_pose_to_translator(self):
        spec=importlib.util.spec_from_file_location('validate_live_target_test',HERE/'validate.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        prim=types.SimpleNamespace(IsValid=lambda:True)
        stage=types.SimpleNamespace(GetPrimAtPath=lambda path:prim)
        usd=types.SimpleNamespace(get_context=lambda:types.SimpleNamespace(get_stage=lambda:stage))
        pxr=types.SimpleNamespace(UsdGeom=types.SimpleNamespace(GetStageMetersPerUnit=lambda stage:1.))
        env=types.SimpleNamespace(scene=types.SimpleNamespace(objects=[types.SimpleNamespace(name=module.APPLE)]),agents=[])
        live=[3.583745002746582,7.418276309967041,.4235953986644745]
        with patch.dict(sys.modules,{'omni':types.SimpleNamespace(usd=usd),'omni.usd':usd,'pxr':pxr}), \
             patch.object(module,'pose',lambda p:([3.5979461669921875,7.3694,.43435],[0,0,0,1])), \
             patch.object(module,'rigid_sample',lambda p:dict(valid=True,position_m=live,quaternion_xyzw=[0,0,0,1])):
            result=module.world_state(None,env)
        self.assertEqual(result[module.APPLE][:3],live)
        self.assertAlmostEqual(module.LAST_TARGET_STATE['delta_m'],.05202142050935413)
    def setUp(self):
        self.skill = Harness()
        self.skill.franka_explode = self.skill.explode
        self.skill.franka_instant = self.skill.instant
        self.rows = []
        self.emit = lambda kind, **kw: self.rows.append(dict(event=kind, **kw))
        self.runner = ExecutionRunner(self.skill, self.skill.agent.step,
                                      ExecutionPolicy(skill_steps=100, task_steps=200, stall_steps=20))

    def run_command(self, command):
        return run_batch(self.runner, command, self.skill.agents_dict, self.emit, 1, 1)

    def test_stepped_motion_and_pose_endpoints(self):
        result = self.run_command(move())
        self.assertTrue(result['success'])
        end = self.rows[-1]
        self.assertTrue(end['motion_before']['valid'])
        self.assertGreater(end['motion_after']['position'][0]-end['motion_before']['position'][0], .12)

    def test_locomotion_log_uses_base_not_cached_fk(self):
        self.skill.agent.base_position[:]=[2.,3.,.4]
        sample=motion_sample(self.skill.agent,'aliengo_dog_move_with_waypoints')
        self.assertEqual(sample['source'],'robot_base_world')
        self.assertEqual(sample['position'],[2.,3.,.4])

    def test_arm_log_labels_fk_reference(self):
        sample=motion_sample(self.skill.agent,'aliengo_arm_pick')
        self.assertEqual(sample['source'],'kinematic_fk_world')

    def test_native_arm_source_is_not_mislabeled_as_fk(self):
        self.skill.agent.ee_pose_source='PhysX_dynamic_control/gripperStator'
        sample=motion_sample(self.skill.agent,'aliengo_arm_pick')
        self.assertEqual(sample['source'],'PhysX_dynamic_control/gripperStator')

    def test_failure_raises_before_successor(self):
        with self.assertRaises(SkillFailure):
            self.run_command({'franka_0': ['franka_explode', {}]})
            self.run_command(move())
        self.assertEqual(len([row for row in self.rows if row['event']=='skill_begin']), 1)

    def test_index_is_not_silently_rewritten(self):
        command = move();command['franka_0'][1]['waypoint_ind']=1
        with self.assertRaisesRegex(ValueError, 'index zero'):
            self.run_command(command)
        self.assertEqual(self.skill.agent.control_count, 0)

    def test_skill_budget_recognized_only_for_matching_case(self):
        self.runner.policy.skill_steps = 1
        with self.assertRaises(SkillFailure) as raised:
            self.run_command(move())
        self.assertTrue(expected_budget_case('skill-budget', raised.exception))
        self.assertFalse(expected_budget_case('task-budget', raised.exception))
        self.assertFalse(expected_budget_case('normal', raised.exception))

    def test_global_counter_persists_between_batches(self):
        self.runner.policy.task_steps=2
        self.run_command({'franka_0':['franka_instant',{}]})
        with self.assertRaises(SkillFailure) as raised:
            self.run_command(move())
        self.assertTrue(expected_budget_case('task-budget',raised.exception))
        self.assertEqual(raised.exception.result['info']['task_steps_used'],2)

    def test_empty_grasp_not_a_budget_pass(self):
        self.skill.agent.contact=False
        with self.assertRaises(SkillFailure) as raised:
            self.run_command(pick())
        self.assertFalse(expected_budget_case('skill-budget',raised.exception))
        self.assertEqual(raised.exception.result['info']['reason'],'empty_grasp_or_missing_contact')

    def test_guard_preserves_recorded_step_hook(self):
        calls=[]
        guard=StepGuard(lambda:calls.append('video_step'),lambda:calls.append('health'),self.emit,clock=lambda:0)
        guard.begin(120);guard();guard()
        self.assertEqual(calls,['video_step','health','video_step'])

    def test_wall_timeout_is_not_simulation_budget(self):
        now=[0];calls=[]
        guard=StepGuard(lambda:calls.append('step'),lambda:None,self.emit,clock=lambda:now[0])
        guard.begin(2);now[0]=2
        with self.assertRaisesRegex(TimeoutError,'harness_command_wall_seconds'):
            guard()
        self.assertEqual(calls,[])
        self.assertEqual(self.rows[-1]['event'],'COMMAND_WALL_TIMEOUT')

    def test_real_cooperate_uses_one_runner_for_entire_plan(self):
        spec=importlib.util.spec_from_file_location('validate_t1_for_test',HERE/'validate.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        og=types.SimpleNamespace(sim=types.SimpleNamespace(step=self.skill.agent.step))
        env=types.SimpleNamespace(agents=[types.SimpleNamespace(name='franka_0')])
        task=types.SimpleNamespace(defaults_Merom_1_int_Task1=types.SimpleNamespace(agent_name_list=['franka_0']))
        translator=types.SimpleNamespace(translate=lambda action:[move(target=action[2])])
        instances=[]
        class CountedRunner(ExecutionRunner):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs);instances.append(self)
        saves={}
        with patch.dict(sys.modules,{'haskillset':types.SimpleNamespace(SkillSet=lambda *args:self.skill), 'tasks':task}), \
             patch.dict(os.environ,{'COHERENT_TASK_STEPS':'200','COHERENT_STALL_STEPS':'30'}), \
             patch('execution_runtime.ExecutionRunner',CountedRunner), \
             patch('execution_runtime.append_execution_event',lambda row:None), \
             patch.object(module,'load_translator',lambda get_state:(translator,[['franka_0','move',[.15,0,0]],['franka_0','move',[.3,0,0]]])), \
             patch.object(module,'world_state',lambda *args:{'franka_0':[0]*7,module.APPLE:[0]*7}), \
             patch.object(module,'native',lambda:{'invalid_physx_transforms':{}}), \
             patch.object(module,'save',lambda name,value:saves.update({name:value})), \
             patch.object(module,'event',self.emit), \
             patch.object(module,'rigid_sample',lambda path:{}), \
             patch.object(module,'goal_evidence',lambda *args:{'released':True,'stable':True,'inside':True}):
            self.assertTrue(module.cooperate(og,env,types.SimpleNamespace(skill_steps=100,skill_seconds=120)))
        self.assertEqual(len(instances),1)
        ends=[row for row in self.rows if row['event']=='skill_end']
        self.assertGreater(ends[1]['info']['task_steps_used'],ends[0]['info']['task_steps_used'])
        self.assertEqual(saves['execution-budget.json']['task_steps'],200)
        self.assertEqual(saves['goal.json']['verification_basis'],'native')
        row=next(event for event in self.rows if event['event']=='goal_evidence')
        self.assertEqual(row['verification_basis'],'native')
        self.assertTrue(row['goal_conditions_met'])


class FinalizerTests(unittest.TestCase):
    def run_finalizer(self, result, code, goal=None):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'result.json').write_text(json.dumps(result),encoding='utf-8')
            if goal is not None:
                (root/'goal.json').write_text(json.dumps(goal),encoding='utf-8')
            process=subprocess.run([sys.executable,str(HERE/'finalize.py'),'--output',str(root),'--exit-code',str(code)],
                                   capture_output=True,text=True,encoding='utf-8')
            return process.returncode,json.loads((root/'result.json').read_text()),(root/'feedback.txt').read_text()

    def test_placement_failure_includes_metric_margin_and_reason(self):
        failure=dict(phase='clear_basket',reason='vertical_retreat_stalled',floor_enclosed=True,
                     retreat_height_m=.084949548,required_retreat_m=.085,retreat_margin_m=-.000050452)
        code,_,feedback=self.run_finalizer(dict(status='skill_failed',exit_code=1,
            failure_skill='franka_place',failure_result=dict(info=failure)),0)
        self.assertEqual(code,1)
        self.assertIn('failure_reason: vertical_retreat_stalled',feedback)
        self.assertIn('retreat_height_mm: 84.9495',feedback)
        self.assertIn('retreat_margin_mm: -0.0505',feedback)

    def test_enclosure_evidence_alone_does_not_override_final_status(self):
        goal=dict(inside=False,on_top=False,stable=True,released=True,
                  basket_probe=dict(gap_m=0.,floor_enclosed=True))
        code,result,feedback=self.run_finalizer(dict(status='goal_unverified',exit_code=3),0,goal)
        self.assertEqual(code,3)
        self.assertEqual(result['goal_checks'],goal)
        self.assertEqual(result['test_outcome'],'failed')
        self.assertIn('goal_checks:',feedback)

    def test_physical_basis_survives_finalization_and_health_still_blocks(self):
        from policy import assess_goal
        goal=dict(inside=False,on_top=False,stable=True,released=True,carry_joint_present=False,
                  basket_probe=dict(gap_m=0.,xy_error_m=.0126303,floor_enclosed=True,
                                    floor_source='/World/breakfast_table_skczfi_0/base_link/mesh'))
        goal.update(assess_goal(goal))
        for healthy in (True,False):
            status,exit_code=('goal_verified',0) if healthy else ('goal_unverified',3)
            summary=dict(status=status,exit_code=exit_code,health_after='passed' if healthy else 'blocked')
            code,result,feedback=self.run_finalizer(summary,0,goal)
            self.assertEqual(code,exit_code)
            self.assertEqual(result['test_outcome'],'passed' if healthy else 'failed')
            self.assertEqual(result['goal_checks'],goal)
            self.assertIn('verification_basis: physical_containment',feedback)
            self.assertIn('native_relation_verified: False',feedback)
            self.assertIn('physical_containment_verified: True',feedback)

    def test_budget_case_is_not_whole_task_completion(self):
        code,result,feedback=self.run_finalizer({'status':'budget_verified','case':'task-budget','exit_code':0,
            'failure_result':{'info':{'limit_source':'global_task_budget'}}},0)
        self.assertEqual(code,0)
        self.assertFalse(result['execution_completed'])
        self.assertIn('global_task_budget',feedback)
        self.assertEqual(result['test_outcome'],'passed')
        self.assertEqual(result['test_scope'],'budget_mechanism_only')

    def test_real_skill_failure_remains_failure(self):
        code,result,_=self.run_finalizer({'status':'skill_failed','exit_code':1},1)
        self.assertNotEqual(code,0)
        self.assertEqual(result['status'],'skill_failed')
        self.assertEqual(result['test_outcome'],'failed')

    def test_container_timeout_not_global_step_budget(self):
        code,result,_=self.run_finalizer({'status':'running'},124)
        self.assertEqual(code,124)
        self.assertEqual(result['status'],'timeout')
        self.assertIsNone(result['t1_failure_info'].get('limit_source'))


if __name__=='__main__':unittest.main()
