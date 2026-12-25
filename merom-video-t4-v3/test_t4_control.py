"""Real direct scheduler and T3 fixture plant, synthetic RGB-D, no remote service."""
from contextlib import ExitStack, redirect_stdout
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from t3_trials import Plant, SCENE, ROOT, HERE, PUBLISHER, PICK, LOAD, TAKEOFF, UNLOAD, ARM, DOG, UAV, GOAL
import validate
from feedback_protocol import FeedbackGate, feedback_item, frame, ready, replay
from t1_adapter import SkillFailure
from t4_audit import audit, read_rows
from t4_contract import CAMERA_PREFIX, FRAME_SOURCES, PICKS
from t4_vlm import VLM
from test_t4_localization import sphere
from test_t4_object_geometry import make_frame, source_output
from test_t1_execution import Harness

# Load native OpenCV before the fake robot modules' temporary sys.modules
# scope. Re-importing the extension after the scope rolls back is unsafe.
try:
    import cv2
except (ImportError, OSError, AttributeError):
    cv2=None


class Camera:
    def __init__(self, plant, fault):
        self.seq, self.flat, self.plant, self.fault = 0, fault == 'flat', plant, fault
        self.diagnostics = {a: dict(frame_source=FRAME_SOURCES[0]) for a in (ARM, DOG, UAV)}
        self.surface, _ = sphere(319.5, 239.5, .45)
        self.held, _ = sphere(319.5, 239.5, .2)

    def capture(self, name, depth=False):
        self.seq += 1
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[self.surface < .5, 1] = 180
        rgb[0, 0, 0] = self.seq
        retreated = bool(getattr(self.plant, 'retreated', False))
        if name == ARM and retreated and self.fault != 'source_repeat':
            rgb[:100, :100, 0] = 167
        frame = dict(camera_id=CAMERA_PREFIX+name, frame_id=self.seq, rgb=rgb)
        if depth:
            # Intentionally offset from the fixture's private apple coordinates.
            eye = [3.55, 7.4, .87] if name == DOG else [-.64, 7.43, 1.45]
            frame['geometry'] = dict(camera_id=frame['camera_id'], frame_id=self.seq,
                depth_m=np.full_like(self.surface, .45) if self.flat else self.surface,
                source='DepthLinear', position_m=eye, usd_wxyz=[1., 0., 0., 0.], focal_px=384.)
            if name == ARM:
                tick = self.plant.at
                travel = float(np.clip((tick-81)*.015, 0., .06))
                if getattr(self.plant, 'inspected', False) and self.fault != 'hand_repeat':
                    travel += .030
                held = self.fault != 'hand_static' and not (self.fault == 'hand_slip' and tick>85)
                shifted = retreated and self.fault not in ('source_repeat','source_stale_pose')
                observed = make_frame(seq=self.seq, pre=not tick, travel=travel, held=held,
                                      distance=(.45+.091*getattr(self.plant,'scans',0)) if shifted and not tick else .45)
                if self.fault=='hand_motion_conflict' and tick:
                    from test_t4_relative_motion import textured
                    textured(observed)
                frame.update(rgb=observed['rgb'], geometry=observed['geometry'])
                if tick == 85 and self.fault == 'hand_hidden_end':
                    frame['rgb'][frame['rgb'][:,:,0] == 174] = [24,157,84]
                if tick == 85 and self.fault == 'hand_open_end':
                    frame['geometry']['jaw_m'] = [.04,.04]
                if retreated and self.fault != 'source_repeat':
                    frame['rgb'][:100, :100, 0] = 20+34*self.plant.scans
                if self.fault == 'source_missing_chain':
                    frame['geometry'].pop('arm_chain_m')
                if self.fault == 'source_arm' and not retreated:
                    frame['geometry']['arm_chain_m'][0] = [-.64, 7.43, 1.]
                if (self.fault.startswith('source_') and
                        self.fault not in ('source_empty', 'source_inconclusive', 'source_arm',
                                           'source_repair','source_relation','source_auth','source_corrected',
                                           'source_reject','source_identity','source_bad_clear') and
                        (not retreated or self.fault in ('source_still_blocked', 'source_repeat'))):
                    frame['geometry']['depth_m'][:] = .025
            if name == DOG and not self.plant.at and not self.flat:
                target = self.surface < .45
                frame['geometry']['depth_m'] = np.where(target,self.surface,np.float32(.485))
                rgb[:] = [106,72,45]
                rgb[target] = [89,140,40]
                rgb[0,0,0] = self.seq
            if name == DOG and self.plant.fn == PICK and self.plant.at:
                # Simulated sensor correlated only to mock actuator ticks.
                tick = self.plant.at
                travel = float(np.clip((tick-147)*.015, 0., .06))
                if getattr(self.plant,'dog_inspected',False) and self.fault!='dog_duplicate':
                    travel += .030
                tray = .235 + travel
                surface = self.held
                static = self.fault=='left_behind' or (self.fault=='dog_slip' and tick>151)
                if static:
                    surface, _ = sphere(319.5, 239.5, .2 + travel)
                apple = surface < .2 + (travel if static else 0)
                frame['geometry'].update(position_m=[3.55, 7.4, .62+travel],
                    depth_m=np.where(apple, surface, np.float32(tray)))
                rgb[:] = [106, 72, 45]
                if self.fault != 'duplicate':
                    shift = int(travel*360) if tick >= 142 else tick
                    rgb[shift%40::40, :] = [55, 30, 18]
                rgb[apple] = [89, 140, 40]
                if self.fault=='dog_unsettled' and tick>151:
                    frame['geometry']['position_m'][0] += .02*(tick%2)
                if self.fault in ('dog_motion_only','dog_weak_identity') or self.fault.startswith('dog_dispute'):
                    # Oblique view with visible free rays behind the lifted part.
                    observed = make_frame(position=(3.55,7.4,.42), travel=travel,
                                          color=(89,140,40), seq=self.seq)
                    if self.fault.startswith('dog_dispute') and self.fault!='dog_dispute_textureless':
                        from test_t4_relative_motion import textured
                        textured(observed)
                    frame['rgb'] = observed['rgb']
                    if self.fault.startswith('dog_dispute_closure') and tick<142:
                        frame['rgb'][:,70:100] = [87,97,120]
                    for k in ('depth_m','position_m','usd_wxyz'):
                        frame['geometry'][k] = observed['geometry'][k]
        return frame


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ,COHERENT_T4_STAGE='full'))
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.dict(os.environ, COHERENT_TASK_STEPS='984',
            COHERENT_T4_MODEL='', COHERENT_APPLE_RADIUS_M='0.035',
            COHERENT_FEEDBACK_LOG=str(self.root/'feedback-t2.jsonl'),
            COHERENT_EXECUTION_LOG=str(self.root/'execution-t1.jsonl')))

    def execute(self, fault='', physical='normal'):
        if (self.root/'planner').exists():
            self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
            os.environ.update(COHERENT_FEEDBACK_LOG=str(self.root/'feedback-t2.jsonl'),
                              COHERENT_EXECUTION_LOG=str(self.root/'execution-t1.jsonl'))
        plant = self.plant = Plant(physical)
        if fault.startswith(('source_', 'hand_', 'dog_')) or fault in ('temporal_retry','occluded_pick'):
            # The first 16 commands include 14 T3 verification ticks in this fixture.
            before_pick = sum(s['steps'] for s in SCENE['skills'][:16]) + 14
            os.environ['COHERENT_TASK_STEPS'] = str(before_pick + 2) if fault=='source_budget' else '1100'
        plant.binding_diagnostics = lambda: dict(contacts=['PRIVATE_CONTACT'])
        for name, agent in plant.agents.items():
            agent.name = name
            pose = SCENE['actions'][0]['before'][name]
            agent.base_position = np.array(pose[:3])
            agent.orientation = np.array(pose)[[6, 3, 4, 5]]
        # The fixture plant's generic control overwrites base pose on every arm
        # motion. Keep robot localization independent of the moving wrist.
        base = {}
        for name in (ARM, DOG):
            a = plant.agents[name]
            base[name] = (a.base_position.copy(), a.orientation.copy())
            a.get_curr_position_orientation = lambda key=name: base[key]
        def arm_base():
            p, q = base[DOG]
            return p + [.2 if abs(q[0]) > .5 else -.2, 0., .06], q
        plant.agents[DOG].get_arm_base_position_orientation = arm_base
        plant.agents[DOG].gripper.get_joint_positions = lambda: (
            [-.73] if (plant.holder == DOG or (plant.fn == PICK and plant.at)) and
            fault != 'conflict' else [-1.57])
        plant.agents[ARM].gripper.get_joint_positions = lambda: (
            [.034, .033] if plant.holder == ARM or (plant.fn == UNLOAD and plant.at >= 79) else [.04, .04])
        task = NS(**runpy.run_path(str(ROOT/'tasks/defaults_Merom_1_int_Task1.py')))
        modules = dict(haskillset=NS(SkillSet=lambda *args:plant),
                       tasks=NS(defaults_Merom_1_int_Task1=task))
        loader, batch, control = validate.load_translator, validate.run_batch, plant.control
        self.targets, self.calls = [], []

        def record(agent_name, **args):
            if plant.fn in PICKS and not plant.at:
                self.targets.append((args['visual_target'], args['waypoint_pos'][0].tolist()))
            result = control(agent_name, **args)
            if plant.fn == PICK and plant.at == 3 and fault == 'early_stop':
                return True, False, dict(phase='unfold_align', reason='arm_model_pose_mismatch')
            if plant.fn == PICK and plant.at >= 140:
                if plant.at <= 151:
                    result[2]['wrist_command'] = ('descend' if plant.at < 142 else
                                                  'close' if plant.at <= 147 else
                                                  'lift' if plant.at < 151 else 'lift_end')
            if plant.fn == UNLOAD and 77 <= plant.at <= 85:
                result[2]['wrist_command'] = ('descend' if plant.at<79 else 'close' if plant.at<=81
                                               else 'lift' if plant.at<85 else 'lift_end')
            if result[0] and plant.fn == 'aliengo_dog_move_with_waypoints':
                dog = plant.agents[DOG]
                base[DOG] = (dog.base_position.copy(), dog.orientation.copy())
            return result
        plant.control = record

        def dispatch(runner, command, agents, emit, index, j, gate):
            row = (SCENE['skills'][plant.begin] if plant.begin < 21 else
                   dict(agent=ARM, skill=GOAL, steps=20))
            plant.select(row)
            return batch(runner, command, agents, emit, index, j, gate)

        wire_grasps=[]
        def respond(request, timeout):
            message = json.loads(request.data)['messages'][-1]['content']
            count = len(message)-1
            self.calls.append((plant.fn, count, message[0]['text']))
            if count==3 and plant.fn in PICKS:
                wire_grasps.append([hashlib.sha256(base64.b64decode(
                    part['image_url']['url'].split(',',1)[1],validate=True)).hexdigest()
                    for part in message[1:]])
            if fault == 'api_error' or (fault == 'temporal_error' and count == 3):
                raise TimeoutError('PRIVATE_TRANSPORT_DETAIL')
            answer = dict(visual='succeeded', reason='synthetic')
            if count == 3 and plant.fn in PICKS:
                obs=dict(target_identity='yes',between_fingers='yes',support_view='obscured',
                         slipping='no',occlusion='partial')
                answer['observations']=obs
                shifted=getattr(plant,'dog_inspected' if plant.fn==PICK else 'inspected',False)
                if (fault.startswith('dog_dispute') and plant.fn==PICK or
                        fault=='hand_motion_conflict' and plant.fn==UNLOAD):
                    if not shifted or fault=='dog_dispute_persists':
                        answer.update(visual='unknown',reason='原承载处可见同一物体。')
                        obs.update(support_view='same_site')
                    elif fault.endswith(('loss','slip')):
                        answer.update(visual='failed', reason='目标已滑出')
                        obs.update(between_fingers='no',slipping='yes')
                    elif fault.endswith('uncertain'):
                        answer.update(visual='unknown',reason='两指间目标可见，原参照不明。')
                        obs.update(support_view='unknown')
                    else:
                        obs.update(support_view='gap')
                if fault in ('temporal_retry','dog_duplicate','dog_block') and len(self.calls)==2:
                    answer['visual']='unknown'
                    obs.update(target_identity='unknown')
                if fault in ('dog_motion_only','dog_weak_identity') and plant.fn==PICK:
                    answer.update(visual='unknown',reason='目标可见，运动尚不清楚。')
                    obs.update(support_view='gap')
                    if fault=='dog_weak_identity':
                        obs.update(target_identity='unknown')
                if fault=='occluded_pick':
                    obs.update(occlusion='severe')
                if plant.fn==UNLOAD and (fault=='hand_covered' or
                        fault in ('hand_retry','hand_repeat','hand_block') and not shifted):
                    answer['visual']='unknown'
                    obs.update(target_identity='unknown')
            if count == 1 and plant.fn == PICK:
                if fault == 'retry' and len(self.calls) == 1:
                    answer.update(visual='unknown')
                elif fault == 'no_apple':
                    answer.update(visual='failed')
                else:
                    answer.update(apple_xy=[.5, .5])
            if count == 1 and plant.fn == UNLOAD:
                answer = source_output()
                scans=getattr(plant,'scans',0)
                calls=sum(a==UNLOAD and k==1 for a,k,_ in self.calls)
                if fault == 'source_empty':
                    answer.update(visual='failed', target='empty')
                elif fault=='source_auth':
                    from urllib.error import HTTPError
                    raise HTTPError('local',401,'PRIVATE_AUTH',{},None)
                elif fault in ('source_repair','source_corrected','source_relation','source_reject',
                               'source_bad_clear','source_protocol','source_multiple','source_identity'):
                    if (fault=='source_repair' and calls==1 or fault=='source_protocol' and not scans
                            or fault=='source_bad_clear'):
                        answer.pop('visibility')
                    if fault=='source_multiple' and scans<2:
                        answer.update(visual='unknown',visibility='occluded',target='uncertain')
                elif fault == 'source_inconclusive':
                    answer.update(visual='unknown', target='uncertain')
                elif (fault.startswith('source_') and fault != 'source_arm'
                      and not getattr(plant, 'retreated', False)):
                    answer.update(visual='failed', source_container='other',
                                  target='uncertain', visibility='occluded', source_box=None)
                if answer['visual'] != 'succeeded':
                    answer.pop('object_xy')
                    answer.pop('object_box')
            if count==2 and plant.fn==UNLOAD:
                answer=dict(visual='succeeded',source_match='yes',target_inside='yes',
                            identity_fit='match',identity_cue='structure',
                            visibility='clear', reason='observed in region')
                if (fault=='source_relation' and not getattr(plant,'scans',0)
                        or fault=='source_reject'):
                    answer.update(visual='failed',source_match='no',target_inside='no',identity_fit='mismatch')
                if fault=='source_identity':
                    # A similar container can hold the right target and still be the wrong source.
                    answer.update(identity_fit='mismatch',identity_cue='outline')
                if fault=='source_corrected' and sum(a==UNLOAD and k==2 for a,k,_ in self.calls)==1:
                    answer.pop('source_match')
            if plant.fn == LOAD and count > 1 and fault == 'occlusion':
                answer.update(visual='unknown')
            if plant.fn == TAKEOFF and count == 1 and fault == 'no_payload':
                answer.update(visual='failed')
            if plant.fn == GOAL and fault == 'goal_rejected':
                answer.update(visual='failed')
            payload = dict(choices=[dict(message=dict(content=json.dumps(answer)))])
            return io.BytesIO(json.dumps(payload).encode())

        client = VLM()
        with ExitStack() as stack:
            if fault.startswith(('source_', 'hand_', 'dog_')) or fault in ('temporal_retry','occluded_pick'):
                class Retreat:
                    steps = 0

                    def __init__(self, skills, name, mode='search', geometry=None, memory=None, context=None):
                        self.mode = mode
                        if mode=='inspect':
                            assert context[0].shape[:2]==geometry['depth_m'].shape
                        assert name in (ARM,DOG) and skills is plant
                        self.name=name

                    def tick(self):
                        if fault in ('source_unsafe','hand_block','dog_block','dog_dispute_block'):
                            return dict(status='blocked', reason='jaw_not_open', steps=self.steps)
                        if self.mode=='inspect' and self.steps>=3:
                            if self.name==DOG:
                                plant.dog_inspected=True
                            else:
                                plant.inspected=True
                        if self.steps == 6 and fault not in ('source_timeout','source_budget'):
                            if self.mode == 'inspect':
                                if fault=='dog_dispute_velocity':
                                    return dict(status='blocked',steps=self.steps,travel_m=.030,
                                        stable_steps=0,pose_stable_steps=6,capture_candidate=True,
                                        reason='observation_velocity_disagreement')
                                return dict(status='ready', steps=self.steps, travel_m=.030,
                                            stable_steps=3,pose_stable_steps=3,reason='observation_pose_settled')
                            plant.retreated = True
                            plant.scans = getattr(plant,'scans',0)+1
                            return dict(status='ready', steps=self.steps, travel_m=.091,
                                        stable_steps=3, reason='observation_pose_settled')
                        self.steps += 1
                        return dict(status='running',reason='observation_retreat',steps=self.steps,pose_stable_steps=max(0,self.steps-3))
                stack.enter_context(patch('t4_franka_observe.ObserveMotion', Retreat))
                stack.enter_context(patch('t4_dog_observe.ObserveMotion', Retreat))
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(patch.multiple(validate, OUT=self.root, run_batch=dispatch,
                load_translator=lambda getter:loader(getter,PUBLISHER),
                world_state=lambda *a:self.fail('planner accessed world_state'),
                native=lambda:dict(invalid_physx_transforms={})))
            stack.enter_context(patch('t3_observation.Live', return_value=plant))
            stack.enter_context(patch.object(VLM, 'from_env', return_value=client))
            stack.enter_context(patch.object(client._http, 'open', side_effect=respond))
            stack.enter_context(redirect_stdout(io.StringIO()))
            args = NS(skill_steps=1200, skill_seconds=120, perception='vlm')
            env = NS(agents=list(plant.agents.values()))
            try:
                self.assertTrue(validate.cooperate(NS(sim=NS(step=plant.step)), env, args,
                                                    Camera(plant, fault)))
                self.failure = None
            except SkillFailure as exc:
                self.failure = exc
        self.rows = read_rows(self.root/'feedback-t2.jsonl')
        self.report = audit(self.root, self.rows, control=True)
        self.assertNotIn('PRIVATE_', (self.root/'planner/inputs.jsonl').read_text())
        self.assertNotIn('PRIVATE_', str(self.calls))
        # Verify the PNG bytes going to the mock HTTP server, independently
        # of the role lists generated by the execution recorder.
        recorded=[request['images'] for row in read_rows(self.root/'model/decisions.jsonl')
                  if row['skill'] in PICKS for request in row['requests'] if request['stage']=='post']
        self.assertEqual(wire_grasps,recorded)
        self.assertEqual(replay(self.rows)['halted'], bool(self.failure))

    def finalize(self, status):
        result = dict(status=status, perception='vlm', exit_code=int(bool(self.failure)))
        if self.failure:
            result.update(failure_result=self.failure.result, failure_skill=self.failure.skill)
        report = self.root/'result.json'
        report.write_text(json.dumps(result))
        proc = subprocess.run([sys.executable, '-B', str(HERE/'finalize.py'), '--mode', 'all',
            '--output', str(self.root), '--exit-code', str(result['exit_code'])],
            env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True)
        self.assertEqual(proc.returncode, result['exit_code'], proc.stderr)
        final = json.loads(report.read_text(encoding='utf-8'))
        self.assertEqual(final['status'], status)
        self.assertTrue(final['t2_feedback']['verified'])
        self.assertTrue(final['t4_evidence']['verified'])

    @unittest.skipUnless(cv2 is not None, 'Real optical flow requires OpenCV')
    def test_reobserved_motion_both_grippers(self):
        from replay_wrist import replay_wrist
        for index,fault in enumerate(('dog_dispute','hand_motion_conflict')):
            with self.subTest(fault=fault):
                self.execute(fault)
                diag=self.report['wrist_diagnostics'][index]
                self.assertTrue(diag['motion_conflict'],diag)
                self.assertEqual(self.report['motion_conflicts'],1)
                self.assertEqual(self.report['resolved_motion_conflicts'],1)
                self.assertTrue(diag['inspection_requested'])
                self.assertEqual(diag['separation_observations'],['same_site','gap'])
                self.assertEqual(diag['terminal_flow']['state'],'succeeded',diag)
                self.assertEqual(diag['fusion_path'],'reobserved_motion',diag)
                self.assertIsNone(self.failure)
                self.assertTrue(replay_wrist(self.root)['verified'])
                self.finalize('goal_verified')
                review=(self.root/'evaluation/review.html').read_text(encoding='utf-8')
                self.assertIn('首轮运动判断冲突',review)
                self.assertIn('终点光流',review)
                path=self.root/'model/decisions.jsonl'
                data=read_rows(path)
                last=data[diag['command_index']-1]['attempts'][-1]
                self.assertIn('原支撑区',review)
                saved=last['terminal_support']['steps'][1]
                last['terminal_support']['steps'][1]=saved-1
                path.write_text(''.join(json.dumps(x)+'\n' for x in data),encoding='utf-8')
                with self.assertRaises(ValueError):
                    audit(self.root)
                last['terminal_support']['steps'][1]=saved
                target=last['terminal_flow']
                target['measurements'][-1]['held']=0
                path.write_text(''.join(json.dumps(x)+'\n' for x in data),encoding='utf-8')
                self.assertEqual(audit(self.root)['resolved_motion_conflicts'],1)
                self.assertTrue(replay_wrist(self.root)['verified'])

    def test_closure_motion_and_independent_view(self):
        from replay_wrist import replay_wrist
        for suffix in ('', '_uncertain', '_loss'):
            with self.subTest(suffix=suffix):
                self.execute('dog_dispute_closure'+suffix)
                diag=self.report['wrist_diagnostics'][0]
                self.assertEqual(diag['visual_roles'], [['before','k3','k6'],['before','k3','after']])
                self.assertTrue(diag['raw_evidence_conflict'] and not diag['motion_context_read'])
                self.assertEqual(self.report['motion_context_reads'],0)
                self.assertEqual(diag['separation']['visible_gap'], 'yes' if not suffix else 'unknown')
                if suffix:
                    self.assertEqual(diag['fusion_reason'],'motion_conflict_unresolved')
                    self.assertTrue(diag['inspection_requested'])
                    self.assertNotIn(LOAD,self.plant.controls)
                    continue
                self.assertIsNone(self.failure,diag)
                self.assertTrue(diag['new_view_valid'] and diag['conflict_resolved'])
                self.assertEqual(diag['temporal_requests'],2)
                self.assertEqual(self.report['wrist_retries'],1)
                self.assertTrue(replay_wrist(self.root)['verified'])
                self.finalize('goal_verified')
                path=self.root/'model/decisions.jsonl'
                records=read_rows(path)
                records[4]['attempts'][0]['motion_context']=records[4]['attempts'][0]['output']
                path.write_text(''.join(json.dumps(row)+chr(10) for row in records), encoding='utf-8')
                with self.assertRaises(ValueError):
                    audit(self.root,control=True)

    def test_dispute_never_overrides_negative_or_missing_evidence(self):
        for suffix in ('persists','block','slip'):
            with self.subTest(suffix=suffix):
                self.execute('dog_dispute_'+suffix)
                self.assertIsNotNone(self.failure)
                self.assertEqual(self.failure.skill,PICK)
                diag=self.report['wrist_diagnostics'][0]
                self.assertTrue(diag['motion_conflict'])
                self.assertTrue(diag['inspection_requested'])
                self.assertEqual(diag['temporal_requests'],1 if suffix=='block' else 2)
                self.assertEqual(diag['fusion_path'],'blocked',diag)
                self.assertNotIn(LOAD,self.plant.controls)

    def test_diagnostic_latest_can_never_authorize_transport(self):
        from replay_wrist import replay_wrist
        self.execute('dog_dispute_velocity')
        diag=self.report['wrist_diagnostics'][0]
        self.assertEqual(self.failure.skill,PICK)
        self.assertTrue(diag['capture_only'] and diag['inspection_image_stable'])
        self.assertEqual(diag['temporal_requests'],2)
        self.assertEqual(diag['fusion_reason'],'observation_velocity_disagreement')
        self.assertEqual(diag['fused_state'],'unknown')
        self.assertNotIn(LOAD,self.plant.controls)
        self.assertTrue(replay_wrist(self.root)['verified'])
        log=self.root/'model/decisions.jsonl'
        rows=read_rows(log)
        rows[-1]['attempts'][0]['capture_only']=False
        log.write_text(''.join(json.dumps(row)+chr(10) for row in rows),encoding='utf8')
        with self.assertRaises(ValueError):
            audit(self.root,control=True)

    def test_real_stage_boundaries_use_verified_prefixes(self):
        for label,count,last in [('pick',5,PICK),('handover',15,'quadrotor_land'),('receive',17,UNLOAD)]:
            with self.subTest(stage=label),patch.dict(os.environ,COHERENT_T4_STAGE=label):
                self.execute()
                self.assertIsNone(self.failure)
                self.assertEqual(self.report['commands'],count)
                self.assertFalse((self.root/'goal.json').exists())
                row=read_rows(self.root/'model/decisions.jsonl')[-1]
                self.assertEqual((row['skill'],row['state']),(last,'succeeded'))

    def test_unsettled_endpoint_never_uses_old_lift_for_acceptance(self):
        self.execute('dog_unsettled')
        self.assertEqual(self.failure.skill,PICK)
        diag=self.report['wrist_diagnostics'][0]
        self.assertEqual((diag['skip_reason'],diag['temporal_requests']),('unstable_endpoint',0))
        self.assertNotIn(LOAD,self.plant.controls)

    def test_motion_review_independent_of_optical_backend(self):
        from replay_wrist import replay_wrist
        from validate_motion import historical
        with patch('t4_relative_motion.measure_motion', side_effect=RuntimeError('LK disabled')):
            self.execute('dog_dispute_textureless')
            self.assertIsNone(self.failure)
            diag=self.report['wrist_diagnostics'][0]
            self.assertEqual(diag['primary_flow']['reason'],'flow_unavailable')
            self.assertEqual(diag['fusion_path'],'reobserved_motion')
            self.assertEqual(diag['temporal_requests'],2)
            self.assertTrue(replay_wrist(self.root)['verified'])
            calls=historical(self.root)['checks'][0]['post_requests']
            self.assertEqual(len(calls),2)
            self.assertTrue(calls[-1]['uses_terminal'])
            self.assertEqual(calls[0]['steps'][:2],calls[1]['steps'][:2])
            self.assertLess(calls[0]['steps'][-1],calls[1]['steps'][-1])
            self.finalize('goal_verified')
        path=self.root/'model/decisions.jsonl'
        records=read_rows(path)
        del records[4]['attempts'][0]['flow']
        records[4]['attempts'][-1]['terminal_flow']='invalid diagnostic'
        path.write_text(''.join(json.dumps(row)+chr(10) for row in records),encoding='utf-8')
        self.assertTrue(replay_wrist(self.root)['verified'])
        self.finalize('goal_verified')

    def test_full_chain_uses_measured_targets_and_retries_before_motion(self):
        self.execute('retry')
        self.assertIsNone(self.failure)
        self.assertEqual(len(self.calls), 17)
        self.assertEqual(self.report['vlm_requests'], 17)
        from validate_motion import historical
        timings=historical(self.root)['checks']
        self.assertEqual([c['accepted_pre'] for c in timings],['pre_retry','before'])
        for c in timings:
            post,=c['post_requests']
            self.assertTrue(post['uses_terminal'] and post['uses_accepted_pre'])
            self.assertGreaterEqual(post['endpoint_after_lift_steps'],3)
            self.assertEqual(post['steps'][-1],c['terminal_step'])
        self.assertEqual(self.report['motion_context_reads'],0)
        self.assertEqual(self.report['commands'], 22)
        self.assertEqual(self.report['visual_checks'], 8)
        self.assertEqual(self.report['pre_reobservations'], 1)
        self.assertEqual(self.report['task_steps'], 984)
        self.assertEqual([x[0] for x in self.targets], [True, True])
        np.testing.assert_allclose([x[1] for x in self.targets],
                                   [[3.55, 7.4, .42], [-.64, 7.43, 1.]], atol=.001)
        self.finalize('goal_verified')
        (self.root/'sensor/0005-pre_retry.npy').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'depth'):
            audit(self.root)

    def test_flat_depth_cannot_be_replaced_by_private_coordinates(self):
        self.execute('flat')
        self.assertEqual(self.failure.skill, PICK)
        self.assertFalse(self.failure.result['info']['execution_started'])
        self.assertNotIn(PICK, self.plant.controls)
        self.assertEqual(len(self.calls), 2)
        self.finalize('visual_blocked')

    def test_source_retreat_and_second_current_only_fix(self):
        from replay_source import replay as replay_source
        self.execute('source_recover')
        self.assertIsNone(self.failure)
        self.assertEqual(self.report['source_motion_steps'], 6)
        self.assertEqual(self.report['task_steps'], 990)
        self.assertEqual(self.report['commands'], 22)
        self.assertEqual(self.report['pre_reobservations'], 1)
        diag = self.report['source_diagnostics'][0]
        first, second = diag['checks']
        self.assertEqual((first['visual'],first['state'],first['reason']),
                         ('failed','unknown','source_occluded'))
        self.assertEqual(second['step']-first['step'],6)
        wrist=self.report['wrist_diagnostics'][1]
        self.assertEqual(wrist['visual_roles'],[['pre_retry','k3','after']])
        self.assertEqual(wrist['post_steps'][0][0],second['step'])
        self.assertEqual(second['state'],'succeeded')
        self.assertEqual([n for fn,n,_ in self.calls if fn=='franka_pick'],[1,1,2,3])
        report = replay_source(self.root)
        self.assertTrue(report['verified'], report)
        self.assertEqual(report['reason'], 'matched')
        self.assertEqual(report['picks'][0]['prechecks'][1]['center_delta_mm'],0.)
        self.finalize('goal_verified')
        review = (self.root/'evaluation/review.html').read_text(encoding='utf-8')
        self.assertIn('0017-pre_retry.png', review)
        self.assertIn('class="source-box"', review)
        self.assertIn('class="apple-point"', review)
        journal = self.root/'model/decisions.jsonl'
        rec = read_rows(journal)
        rec[16]['prechecks'][0]['state'] = 'failed'
        journal.write_text(''.join(json.dumps(r)+'\n' for r in rec))
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_robot_surface_overrides_a_false_positive_then_uses_new_view_only(self):
        self.execute('source_arm')
        first, second = self.report['source_diagnostics'][0]['checks']
        self.assertEqual(first['visual'], 'succeeded')
        self.assertEqual(first['state'], 'unknown')
        self.assertIn(first['geometry'], ('candidate_on_arm', 'robot_foreground'))
        self.assertGreater(first['arm_fraction'], 0.)
        self.assertEqual(second['state'], 'succeeded')
        self.assertEqual(self.report['source_motion_steps'], 6)
        self.assertIsNone(self.failure)

    def test_missing_franka_encoders_cannot_authorize_vision(self):
        self.execute('source_missing_chain')
        self.assertFalse(self.failure.result['info']['execution_started'])
        self.assertEqual(self.report['source_motion_steps'], 0)
        self.assertNotIn('franka_pick', self.plant.controls)
        self.assertFalse(any(fn=='franka_pick' for fn,_,_ in self.calls))

    def test_source_empty_confirmation_needs_two_measured_views(self):
        self.execute('source_empty')
        self.assertEqual(self.failure.result['steps_used'],6)
        self.assertEqual(self.report['source_diagnostics'][0]['checks'][1]['reason'],
                         'confirmed_empty_source')
        self.assertNotIn('franka_pick', self.plant.controls)
        self.finalize('visual_blocked')

    def test_source_persistent_occlusion_is_terminal_and_never_sends_post(self):
        self.execute('source_still_blocked')
        self.assertFalse(self.failure.result['info']['execution_started'])
        self.assertEqual(self.failure.result['steps_used'], 24)
        self.assertNotIn('franka_pick', self.plant.controls)
        self.assertEqual([n for fn,n,_ in self.calls if fn=='franka_pick'],[1]*5)
        self.finalize('visual_blocked')

    def test_source_repeated_frame_has_no_second_request(self):
        from replay_source import replay as replay_source
        self.execute('source_repeat')
        self.assertEqual([n for fn,n,_ in self.calls if fn=='franka_pick'],[1])
        self.assertEqual(self.report['source_diagnostics'][0]['checks'][1]['reason'],
                         'unchanged_source_view')
        self.assertTrue(replay_source(self.root)['verified'])

    def test_malformed_obstructed_source_recovers_with_paired_new_view(self):
        from replay_source import replay
        self.execute('source_protocol')
        self.assertIsNone(self.failure)
        self.assertEqual(self.report['recovered_model_errors'],2)
        self.assertTrue(self.report['verified'])
        self.assertEqual(self.report['source_motion_steps'],6)
        self.assertEqual(self.report['source_diagnostics'][0]['checks'][0]['reason'],'protocol_occluded')
        self.assertTrue(replay(self.root)['verified'])
        self.finalize('goal_verified')

    def test_invalid_service_does_not_move_on_a_clear_view(self):
        for name,n in [('source_auth',1),('source_bad_clear',2)]:
            with self.subTest(name=name):
                self.execute(name)
                self.assertEqual(self.failure.skill,UNLOAD)
                self.assertFalse(self.report['verified'])
                self.assertEqual(self.report['source_motion_steps'],0)
                self.assertEqual(len([1 for a,k,_ in self.calls if a==UNLOAD]),n)
                self.assertNotIn(UNLOAD,self.plant.controls)

    def test_corrective_request_cannot_count_as_a_new_view(self):
        for name in ('source_repair','source_corrected'):
            with self.subTest(name=name):
                self.execute(name)
                self.assertIsNone(self.failure)
                self.assertEqual(self.report['source_motion_steps'],0)
                self.assertEqual(self.report['recovered_model_errors'],1)
                self.assertEqual(self.report['source_diagnostics'][0]['views'],1)

    def test_multiview_replay_and_memory_tamper(self):
        from replay_source import replay
        from replay_wrist import replay_wrist
        self.execute('source_multiple')
        self.assertIsNone(self.failure)
        self.assertEqual(self.report['source_motion_steps'],12)
        self.assertEqual(self.report['source_diagnostics'][0]['views'],3)
        self.assertTrue((self.root/'sensor/0017-pre_view3.npy').exists())
        self.assertEqual(self.report['wrist_diagnostics'][1]['visual_roles'],
                         [['pre_view3','k3','after']])
        self.assertTrue(replay(self.root)['verified'])
        self.assertTrue(replay_wrist(self.root)['verified'])
        self.finalize('goal_verified')
        path=self.root/'model/decisions.jsonl'
        records=read_rows(path)
        checks=records[16]['prechecks']
        self.assertTrue(checks[-1]['memory']['coverage'])
        checks[-1]['memory']['coverage'].pop()
        path.write_text(''.join(json.dumps(a)+'\n' for a in records),encoding='utf-8')
        self.assertFalse(replay(self.root)['verified'])
        checks[-1]['confirmation']['source_match']='no'
        path.write_text(''.join(json.dumps(a)+'\n' for a in records),encoding='utf-8')
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_rejected_relation_needs_two_fresh_consistent_views(self):
        from t4_search_policy import decide
        self.execute('source_relation')
        self.assertIsNone(self.failure)
        self.assertEqual(self.report['source_motion_steps'],12)
        self.assertEqual([c['reason'] for c in self.report['source_diagnostics'][0]['checks']],
                         ['source_relation_unconfirmed','cross_view_confirmation_required',
                          'source_depth_relation_confirmed'])
        checks=read_rows(self.root/'model/decisions.jsonl')[16]['prechecks']
        uncertain={'reason':'protocol_occluded'}
        for reason in ('empty_needs_confirmation','source_relation_unconfirmed'):
            history=[dict(checks[0],reason=reason),uncertain]
            self.assertEqual(decide(history,checks[1])['reason'],'cross_view_confirmation_required')
            self.assertEqual(decide(history+[checks[1]],checks[2])['state'],'succeeded')

    def test_spatial_match_does_not_determine_identity(self):
        from t4_search import guidance
        from replay_source import replay
        self.execute('source_identity')
        self.assertEqual(self.failure.skill,UNLOAD)
        self.assertNotIn(UNLOAD,self.plant.controls)
        checks=read_rows(self.root/'model/decisions.jsonl')[16]['prechecks']
        for item in checks:
            self.assertEqual(item['confirmation']['target_inside'],'yes')
            self.assertEqual(item['reason'],'source_relation_unconfirmed')
            self.assertIsNone(guidance(item)['source_m'])
            self.assertIsNone(guidance(item)['target_m'])
            self.assertNotIn('localization',item)
        self.assertTrue(checks[-1]['exhausted'])
        self.assertTrue(replay(self.root)['verified'])

    def test_mismatched_source_never_reaches_gripper(self):
        self.execute('source_reject')
        self.assertEqual(self.failure.skill,UNLOAD)
        self.assertTrue(self.report['source_diagnostics'][0]['checks'][-1]['exhausted'])
        self.assertNotIn(UNLOAD,self.plant.controls)

    def test_source_unsafe_retreat_blocks(self):
        self.execute('source_unsafe')
        self.assertEqual(self.failure.result['reason'],'source_observation_blocked')
        self.assertEqual(self.report['source_motion_steps'],0)
        self.assertNotIn('franka_pick', self.plant.controls)

    def test_source_new_pixels_with_stale_calibration_cannot_authorize_a_pick(self):
        from replay_source import replay as replay_source
        self.execute('source_stale_pose')
        self.assertEqual([n for fn,n,_ in self.calls if fn==UNLOAD],[1])
        self.assertNotIn(UNLOAD, self.plant.controls)
        self.assertTrue(replay_source(self.root)['verified'])

    def test_source_observation_bounded(self):
        self.execute('source_timeout')
        self.assertEqual(self.failure.result['reason'],'source_observation_blocked')
        self.assertEqual(self.report['source_motion_steps'],80)
        self.assertNotIn('franka_pick', self.plant.controls)

    def test_source_inconclusive_visual_uses_active_retry(self):
        self.execute('source_inconclusive')
        self.assertEqual(self.failure.result['steps_used'],24)
        self.assertEqual(self.report['pre_reobservations'],4)
        self.assertEqual([n for fn,n,_ in self.calls if fn=='franka_pick'],[1]*5)

    def test_hand_retry_requires_a_measured_view_and_a_terminal_surface(self):
        self.execute('hand_retry')
        self.assertIsNone(self.failure)
        self.assertEqual(self.report['task_steps'], 991)
        self.assertEqual([n for fn,n,_ in self.calls if fn==UNLOAD], [1,2,3,3])
        record = read_rows(self.root/'model/decisions.jsonl')[16]
        first, retry = record['attempts']
        self.assertEqual(first['roles'], ['before','k3','k6'])
        self.assertEqual(first['state'],'unknown')
        self.assertEqual(retry['state'],'succeeded')
        self.assertEqual(retry['roles'][-1],'after')
        self.assertEqual(len(retry['geometry']['measurements']), 4)
        self.finalize('goal_verified')
        from replay_wrist import replay_wrist
        result = replay_wrist(self.root)
        self.assertTrue(result['verified'], result)
        self.assertEqual(len(result['picks']),2)

    def test_hand_replaces_only_a_missing_end_with_active_evidence(self):
        from replay_wrist import replay_wrist
        self.execute('hand_hidden_end')
        self.assertIsNone(self.failure)
        self.assertEqual(self.report['inspection_steps'],6)
        attempts = read_rows(self.root/'model/decisions.jsonl')[16]['attempts']
        first, second = attempts
        self.assertEqual(first['geometry']['reason'],'missing_surface')
        self.assertEqual(second['geometry']['skipped']['reason'],'missing_surface')
        self.assertEqual(second['state'],'succeeded')
        self.assertTrue(replay_wrist(self.root)['verified'])
        journal = self.root/'model/decisions.jsonl'
        data = read_rows(journal)
        data[16]['attempts'][1]['geometry']['skipped']['step'] += 1
        journal.write_text(''.join(json.dumps(d)+'\n' for d in data))
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_open_lift_end_cannot_be_overridden_by_a_later_closure(self):
        self.execute('hand_open_end')
        self.assertEqual(self.failure.skill, UNLOAD)
        self.assertEqual(self.report['inspection_steps'],0)
        self.assertEqual(self.report['wrist_diagnostics'][-1]['fused_state'],'unknown')

    def test_hand_nonmoving_target_or_late_drop_veto_model_success(self):
        for fault in ('hand_static','hand_slip'):
            with self.subTest(fault=fault):
                self.execute(fault)
                self.assertEqual(self.failure.skill, UNLOAD)
                self.assertEqual([n for fn,n,_ in self.calls if fn==UNLOAD], [1,2,3])
                record = read_rows(self.root/'model/decisions.jsonl')[16]
                first, = record['attempts']
                self.assertEqual(first['visual'], 'succeeded')
                self.assertNotEqual(record['state'], 'succeeded')
                if fault == 'hand_slip':
                    self.assertEqual(first['geometry']['state'],'succeeded')
                    self.assertNotEqual(first['terminal_geometry']['state'],'succeeded')

    def test_hand_inspection_denied_duplicate_or_still_hidden(self):
        for fault in ('hand_block', 'hand_repeat', 'hand_covered'):
            with self.subTest(fault=fault):
                self.execute(fault)
                self.assertEqual(self.failure.skill, UNLOAD)
                self.assertEqual([n for fn,n,_ in self.calls if fn==UNLOAD],
                                 [1,2,3,3] if fault=='hand_covered' else [1,2,3])

    def test_source_motion_global_step_limit(self):
        self.execute('source_budget')
        self.assertEqual(self.failure.result['reason'], 'budget_exhausted')
        self.assertEqual(self.report['source_motion_steps'],2)
        self.assertEqual(self.failure.result['budget_remaining'],0)
        self.assertEqual(self.report['task_steps'],617)
        self.assertNotIn('franka_pick', self.plant.controls)

    def test_no_apple_blocks_gripper_before_first_physics_step(self):
        self.execute('no_apple')
        self.assertEqual(self.failure.result['steps_used'], 0)
        self.assertEqual(self.failure.result['evidence']['t4_visual']['state'], 'failed')
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn(PICK, self.plant.controls)
        diagnostic, = self.report['wrist_diagnostics']
        self.assertEqual(diagnostic['skip_reason'], 'precondition_blocked')
        self.assertFalse(diagnostic['execution_started'])
        self.assertIsNone(diagnostic['model_result'])

    def test_early_execution_failure_is_not_a_temporal_model_response(self):
        self.execute('early_stop')
        self.assertEqual(self.failure.skill, PICK)
        self.assertEqual(self.failure.result['steps_used'], 3)
        self.assertEqual(len(self.calls), 1)
        diagnostic, = self.report['wrist_diagnostics']
        self.assertEqual(diagnostic['temporal_requests'], 0)
        self.assertEqual(diagnostic['temporal_status'], 'not_requested')
        self.assertEqual(diagnostic['skip_reason'], 'execution_stopped_before_sampling')
        self.assertEqual(diagnostic['execution_phase'], 'unfold_align')
        self.assertEqual(diagnostic['execution_reason'], 'arm_model_pose_mismatch')
        self.assertIsNone(diagnostic['model_result'])
        self.assertIsNone(diagnostic['geometry_result'])
        self.assertEqual(diagnostic['fused_state'], 'unknown')
        for channel in ('planner/inputs.jsonl', 'model/decisions.jsonl'):
            self.assertNotIn(diagnostic['execution_reason'], (self.root/channel).read_text())
        self.assertNotIn(diagnostic['execution_reason'], str(self.calls))
        self.finalize('skill_failed')
        page = (self.root/'evaluation/review.html').read_text(encoding='utf-8')
        self.assertIn('未调用时序模型', page)
        self.assertIn(diagnostic['execution_reason'], page)
        self.assertNotIn('insufficient_motion', page)
        self.assertNotIn('第 1 轮', page)
        path = self.root/'evaluation/truth.jsonl'
        data = read_rows(path)
        data[-1]['wrist']['temporal_requests'] = 1
        path.write_text(''.join(json.dumps(row)+'\n' for row in data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'wrist execution diagnostic'):
            audit(self.root)

    def test_temporal_call_failure_is_distinct_from_model_unknown(self):
        self.execute('temporal_error')
        diagnostic, = self.report['wrist_diagnostics']
        self.assertEqual(diagnostic['temporal_status'], 'model_error')
        self.assertEqual(diagnostic['temporal_requests'], 1)
        self.assertIsNone(diagnostic['model_result'])
        self.assertIsNone(diagnostic['skip_reason'])
        self.assertFalse(self.report['verified'])

    def test_service_error_never_enters_shadow_mode(self):
        self.execute('api_error')
        self.assertEqual(self.failure.skill, PICK)
        self.assertEqual(self.report['model_errors'], 1)
        self.assertFalse(self.report['verified'])
        self.assertNotIn('PRIVATE_TRANSPORT_DETAIL', (self.root/'evaluation/truth.jsonl').read_text())

    def test_conflicting_encoder_stops_before_inspection(self):
        self.execute('conflict')
        self.assertTrue(self.failure.result['success'])
        self.assertEqual(self.report['conflicts'], 1)
        self.assertEqual(self.report['reobservations'], 0)
        self.assertEqual(self.failure.result['evidence']['t4_visual']['state'], 'unknown')
        self.assertNotIn(LOAD, self.plant.controls)

    def test_motion_sequence_retry_and_depth_replay(self):
        self.execute('temporal_retry')
        self.assertIsNone(self.failure)
        self.assertEqual([c[1] for c in self.calls if c[0] == PICK], [1,3,3])
        record = read_rows(self.root/'model/decisions.jsonl')[4]
        first, retry = record['attempts']
        self.assertEqual(first['roles'], ['before', 'k3', 'k6'])
        self.assertEqual(first['geometry']['state'], 'succeeded')
        self.assertTrue(first['lift_trace'])
        self.assertNotEqual(first['roles'], retry['roles'])
        self.assertTrue(set(record['requests'][2]['images']) - set(record['requests'][1]['images']))
        self.assertEqual(self.report['wrist_retries'], 1)
        diagnostic, franka = self.report['wrist_diagnostics']
        self.assertEqual(franka['temporal_requests'], 1)
        self.assertEqual(diagnostic['temporal_requests'], 2)
        self.assertEqual(diagnostic['model_result'], 'succeeded')
        self.assertGreater(self.report['wrist_samples'], 12)
        from replay_wrist import replay_wrist
        self.assertTrue(replay_wrist(self.root)['verified'])
        decisions = self.root/'model/decisions.jsonl'
        original = decisions.read_bytes()
        for mutation in ('step', 'rise_m', 'roles', 'observations', 'request','trace'):
            data = read_rows(decisions)
            entry = data[4]['attempts'][1]
            if mutation == 'trace':
                data[4]['attempts'][0]['lift_trace'].clear()
            elif mutation == 'roles':
                entry['roles'] = first['roles']
            elif mutation == 'request':
                data[4]['requests'][-1]['images'].reverse()
            elif mutation == 'observations':
                entry['output']['observations']['slipping'] = 'yes'
            else:
                entry['geometry']['measurements'][-1][mutation] += 1
            decisions.write_text(''.join(json.dumps(row)+'\n' for row in data), encoding='utf-8')
            with self.assertRaises(ValueError, msg=mutation):
                replay_wrist(self.root)
            decisions.write_bytes(original)
        (self.root/'sensor/0005-k4.npy').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'depth'):
            audit(self.root)

    def test_clear_identity_allows_independent_motion_but_preserves_original_answer(self):
        from replay_wrist import replay_wrist
        self.execute('dog_motion_only')
        self.assertIsNone(self.failure)
        self.assertEqual([c[1] for c in self.calls if c[0]==PICK],[1,3])
        path = self.root/'model/decisions.jsonl'
        data = read_rows(path)
        first, = data[4]['attempts']
        self.assertEqual(first['visual'],'unknown')
        self.assertEqual(first['state'],'unknown')
        self.assertEqual(data[4]['fusion']['path'],'measured_motion')
        self.assertEqual(data[4]['state'],'succeeded')
        self.assertTrue(replay_wrist(self.root)['verified'])
        self.finalize('goal_verified')
        data[4]['fusion']['path']='visual_and_depth'
        path.write_text(''.join(json.dumps(d)+'\n' for d in data),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'fusion'):
            audit(self.root)

    def test_no_geometry_override_of_uncertain_identity(self):
        self.execute('dog_weak_identity')
        self.assertEqual(self.failure.skill,PICK)
        self.assertNotIn(LOAD,self.plant.controls)
        self.assertEqual(self.report['wrist_retries'],1)
        self.assertEqual(self.report['wrist_diagnostics'][0]['fusion_reason'],'unresolved_visual_evidence')

    def test_dog_supplement_needs_actual_movement_and_permission(self):
        for fault in ('dog_duplicate','dog_block'):
            with self.subTest(fault=fault):
                self.execute(fault)
                self.assertEqual(self.failure.skill,PICK)
                self.assertNotIn(LOAD,self.plant.controls)
                self.assertEqual(self.report['wrist_retries'],0)
                self.assertEqual(self.report['wrist_diagnostics'][0]['fusion_reason'],'inspection_incomplete')

    def test_dog_terminal_slip_vetoes_positive_model_and_lift(self):
        self.execute('dog_slip')
        self.assertEqual(self.failure.skill,PICK)
        self.assertNotIn(LOAD,self.plant.controls)
        f = read_rows(self.root/'model/decisions.jsonl')[4]['fusion']
        self.assertEqual((f['primary'],f['terminal'],f['state']),('succeeded','failed','unknown'))

    def test_repeated_renders_are_not_motion(self):
        self.execute('duplicate')
        self.assertEqual(self.failure.skill, PICK)
        self.assertEqual(self.report['temporal_checks'], 0)
        self.assertEqual(len(self.calls), 1)
        diagnostic, = self.report['wrist_diagnostics']
        self.assertEqual(diagnostic['skip_reason'], 'insufficient_motion')
        self.assertIsNone(diagnostic['model_result'])

    def test_geometric_contradiction_cannot_be_overruled(self):
        self.execute('left_behind')
        self.assertEqual(self.failure.skill, PICK)
        self.assertEqual(self.report['temporal_checks'], 1)
        self.assertEqual(self.report['wrist_unknown'], 1)
        for a in read_rows(self.root/'model/decisions.jsonl')[-1]['attempts']:
            self.assertEqual(a['geometry']['state'], 'failed')
            self.assertTrue(a['conflict'])

    def test_severe_occlusion_cannot_pass_by_geometry(self):
        self.execute('occluded_pick')
        self.assertEqual(self.failure.skill, PICK)
        self.assertEqual(self.report['wrist_retries'], 1)
        self.assertEqual(self.report['wrist_unknown'], 1)
        diagnostic, = self.report['wrist_diagnostics']
        self.assertEqual(diagnostic['temporal_status'], 'evaluated')
        self.assertEqual(diagnostic['model_result'], 'unknown')
        self.assertIsNone(diagnostic['skip_reason'])
        self.assertNotIn(LOAD, self.plant.controls)

    def test_unconfirmed_loading_stops_despite_physical_success(self):
        self.execute('occlusion')
        self.assertEqual(self.failure.skill, LOAD)
        self.assertTrue(self.failure.result['success'])
        self.assertEqual([c[1] for c in self.calls if c[0]==LOAD], [1,2,3])
        self.assertNotIn(TAKEOFF, self.plant.controls)
        self.finalize('visual_blocked')

    def test_missing_payload_stops_before_takeoff(self):
        self.execute('no_payload')
        self.assertEqual(self.failure.skill, TAKEOFF)
        self.assertNotIn(TAKEOFF, self.plant.controls)
        self.assertEqual(self.failure.result['steps_used'], 0)

    def test_visual_success_cannot_override_physical_failure(self):
        self.execute(physical='empty')
        self.assertEqual(self.failure.skill, PICK)
        self.assertFalse(self.failure.result['success'])
        self.assertEqual(self.failure.result['evidence']['t4_visual']['state'], 'succeeded')
        self.assertNotIn(LOAD, self.plant.controls)

    def test_visual_rejection_of_final_goal_cannot_pass(self):
        self.execute('goal_rejected')
        self.assertEqual(self.failure.skill, GOAL)
        self.assertTrue(self.failure.result['success'])
        self.assertFalse(replay(self.rows)['plan_complete'])
        self.finalize('visual_blocked')


class VisualTargetTests(unittest.TestCase):
    def test_live_control_rejects_scene_state_mode_and_missing_camera(self):
        from t4_contract import CameraUnavailable
        with patch.dict(os.environ, COHERENT_T4_MODEL=''):
            with self.assertRaisesRegex(ValueError, 'remote visual'):
                validate.cooperate(None, None, NS(perception='shadow'), Camera(None, ''))
            with self.assertRaises(CameraUnavailable):
                validate.cooperate(None, None, NS(perception='vlm'), None)
        with patch.dict(os.environ, COHERENT_T4_MODEL='fake_model'):
            with self.assertRaisesRegex(ValueError, 'remote visual'):
                validate.cooperate(None, None, NS(perception='vlm'), Camera(None, ''))

    def test_stale_wrong_scope_or_missing_visual_gate_cannot_release_success(self):
        for fault in ('stale', 'missing', 'scope'):
            gate = FeedbackGate('direct')
            gate.receive(ready('direct'))
            head = gate.dispatch({ARM: [GOAL, {}]}, 9, visual_required=True)
            verdict = dict(command_id=head['command_id'], scope='skill_outcome', state='succeeded')
            if fault == 'stale':
                verdict['command_id'] = 'another_command'
            if fault == 'scope':
                verdict['scope'] = 'payload_retention'
            info = dict(status='succeeded', task_steps_used=1, skill_steps_used=1,
                        task_budget=2, skill_budget=2, budget_remaining=1,
                        evidence={} if fault == 'missing' else dict(t4_visual=verdict))
            item = feedback_item(ARM, gate.current['expected'][ARM], info, 'terminal')
            self.assertEqual(gate.receive(frame(head, 'result', {ARM:item})), 'halt')
            with self.assertRaises(ValueError):
                gate.finish_plan()

    def test_panda_approach_uses_supplied_waypoint_even_when_private_pose_differs(self):
        skill = Harness()
        path = '/World/apple_agveuv_0'
        skill._pick_states[ARM] = dict(phase='approach', index=0, target=path)
        target = np.array([[.18, .01, .04]])
        with patch.object(skill, '_franka_move_to_pose', return_value=(False, False, {})) as move:
            skill.franka_pick(ARM, path, target, [[0., 1., 0., 0.]], 0, visual_target=True)
        np.testing.assert_allclose(move.call_args[0][1], [.18, .01, .12])
        np.testing.assert_allclose(target, [[.18, .01, .04]])

    def test_aliengo_drift_does_not_reanchor_to_private_pose(self):
        from unittest.mock import Mock
        skill = Harness(name=DOG)
        skill._last_grasp_evidence[DOG] = {}
        approach = Mock()
        target = np.array([[.31, .04, .02]])
        skill._apple_approach_tick(DOG, '/World/apple_agveuv_0', target,
                                   [[1., 0., 0., 0.]], dict(approach=approach, visual_target=True))
        np.testing.assert_allclose(approach.tick.call_args[0][0], target[0])
        self.assertGreater(np.linalg.norm(target[0]-skill.agent.object_position), .1)
