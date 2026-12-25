"""End-to-end acceptance and adversarial evidence checks on the T2 timing fixture."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from t3_trials import (trial, mock_output, ROOT, HERE, CASES, BIND, GOAL, TAKEOFF, PICK,
                       UNLOAD, LOAD, PLACE, CRUISE, LAND)
from audit_t3 import audit


class TrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {key:trial(key) for key in CASES}

    def test_replay_measured_309_failure_and_no_duplicate_bind(self):
        from t3_trials import BINDING
        report, ends, _ = self.cases['recorded_jump']
        proof = ends[-1]['info']['verification']
        self.assertEqual(report['reason'],'binding_displaced_payload')
        self.assertEqual((report['invalidations'],report['controls'].count(BIND)),(1,1))
        self.assertEqual(proof['bound_frames'],2)
        for field in ('max_bind_shift_m','bound_diameter_m'):
            self.assertAlmostEqual(proof[field], BINDING[field], places=9)
        self.assertEqual(proof['binding_issues'],
                         ['outside_basket','excessive_bind_shift','unstable_after_bind'])
        self.assertNotIn(TAKEOFF,report['controls'])

    def test_arm_returns_before_binding_and_both_interlocks_hold(self):
        report, ends, _ = self.cases['normal']
        controls = report['controls']
        i = controls.index(LOAD)
        self.assertEqual(controls[i+1:i+4], ['aliengo_arm_move_with_waypoints',BIND,TAKEOFF])
        self.assertEqual(ends[i+1]['info']['verification']['stage_after'], 'arm_clear')
        proof = ends[i+2]['info']['verification']
        self.assertGreaterEqual(proof['arm_clearance_m'],.18)
        self.assertEqual(len(proof['binding_trace']), 6)
        for case,reason in [('slide_on_return','load_moved'),('blocked_at_bind','arm_in_flight_column')]:
            report = self.cases[case][0]
            self.assertEqual(report['reason'],reason)
            self.assertNotIn(BIND,report['controls'])
            self.assertNotIn(TAKEOFF,report['controls'])

    def test_only_expected_successes_and_no_advance_after_failure(self):
        for case,(report, ends, rows) in self.cases.items():
            with self.subTest(case=case):
                ok = case in ('normal','exact-budget','temporary_occlusion')
                self.assertEqual(report['plan_complete'],ok)
                self.assertEqual(report['halted'],not ok)
                self.assertEqual(report['stage']=='goal_verified',ok)
                self.assertEqual(sum(not e['success'] for e in ends),int(not ok))
                self.assertEqual(ends[-1]['success'],ok)

    def test_recorded_return_poses_and_distinct_manipulation_budget(self):
        report, ends, _ = self.cases['normal']
        self.assertEqual((len(ends),report['steps'],ends[-1]['steps']), (22,984,20))
        self.assertEqual(ends[-1]['skill'], GOAL)
        self.assertEqual(ends[-1]['info']['goal_checks']['verification_basis'],'physical_containment')
        self.assertFalse(ends[-1]['info']['goal_checks']['native_relation_verified'])
        motions = [e['info']['verification']['arrival'] for e in ends if e['skill']=='franka_move_with_waypoints']
        self.assertEqual(motions, ['marginal','marginal'])
        for e in ends:
            info = e['info']
            v = info['verification']
            if e['skill'] in (PICK,LOAD,UNLOAD,PLACE):
                self.assertTrue(info['operation_started'])
                self.assertGreater(v['arrival_steps'],0)
                self.assertEqual(v['arrival_steps']+info['operation_steps'],e['steps'])
                self.assertEqual(v['operation_budget_at_start'],1200-v['arrival_steps'])
        bound = next(e['info']['verification'] for e in ends if e['skill']==BIND)
        self.assertEqual((bound['free_frames'], bound['bound_frames']), (5,5))
        self.assertGreater(bound['bind_shift_m'],.03)
        self.assertEqual(report['controls'].count(BIND),1)

    def test_pre_execution_is_distinct_from_attempted_skill(self):
        for case, started in [('skill-budget',True),('task-budget',False)]:
            report, ends, _ = self.cases[case]
            self.assertEqual(report['last_steps'], int(started))
            self.assertEqual(report['execution_started'], started)
            self.assertEqual(report['phase']=='pre_execution',not started)
            self.assertEqual(report['steps'],1+int(started))
            self.assertFalse(report['operation_started'])
        report, ends, _ = self.cases['unreachable']
        self.assertNotIn(PICK,report['controls'])
        self.assertEqual(ends[-1]['info']['verification']['arrival'],'not_arrived')
        self.assertFalse(report['operation_started'])

    def test_unattempted_dispatch_is_not_a_negative_arrival(self):
        for case,expected in [('skill-budget','not_arrived'), ('task-budget','not_evaluated')]:
            report, ends, trace = self.cases[case]
            info = ends[-1]['info']
            self.assertEqual(info['verification']['arrival'],expected)
            self.assertEqual(info['status'],'timeout')
            self.assertEqual(trace[-1]['decision'],'halt')
            terminal = trace[-1]['message']['results'][ends[-1]['agent']]
            self.assertEqual(terminal['info'],info)
            self.assertEqual(terminal['phase'],report['phase'])
            self.assertEqual(terminal['steps_used'],int(case=='skill-budget'))
            self.assertNotIn('goal_checks',info)

    def test_host_flags_spurious_zero_step_arrival_label(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mock_output(root,'task-budget')
            ends = [json.loads(l) for l in (root/'events.jsonl').read_text(encoding='utf-8').splitlines()]
            ends[-1]['info']['verification']['arrival'] = 'not_arrived'
            with self.assertRaisesRegex(ValueError, 'Unattempted'):
                audit(root,ends,dict(status='budget_verified'))

    def test_marginal_arm_reach_also_starts_and_accepts_operation(self):
        from unittest.mock import patch
        from t3_trials import Plant
        with patch.object(Plant, 'reach', return_value=.78):
            report, ends, _ = trial('normal')
        self.assertTrue(report['plan_complete'])
        for end in ends:
            if end['skill'] in (PICK,LOAD,UNLOAD,PLACE):
                info = end['info']
                self.assertEqual(info['verification']['arrival'],'marginal')
                self.assertTrue(info['operation_started'])

    def test_host_rejects_a_single_corrupted_bound_frame(self):
        from copy import deepcopy
        from audit_t3 import check_handover
        info = next(e['info'] for e in self.cases['normal'][1] if e['skill']==BIND)
        proof = deepcopy(info['verification'])
        self.assertEqual(check_handover(proof)['samples'],5)
        proof['binding_trace'][2]['apple_local_m'][2] += .03
        with self.assertRaises(ValueError):
            check_handover(proof)

    def test_exact_final_budget_boundary(self):
        self.assertEqual(self.cases['goal-budget'][0]['status'],'timeout')
        self.assertEqual(self.cases['goal-budget'][0]['last_steps'],19)
        self.assertEqual(self.cases['exact-budget'][0]['last_steps'],20)
        self.assertEqual(self.cases['exact-budget'][1][-1]['info']['budget_remaining'],0)

    def test_empty_no_lift_misplaced_unreleased_conflict_stop_takeoff(self):
        for case,reason in [('empty','contact_not_verified'),('no_lift','post_step_grasp_lost'),
                           ('off_center','release_outside_basket'),('not_released','holder_mismatch'),
                           ('stale_sender','holder_mismatch'),('unsettled','aircraft_unsettled'),
                           ('arm_conflict','arm_in_flight_column'),('binding_jump','binding_displaced_payload'),
                           ('wrong_pose','post_step_pose_mismatch')]:
            report = self.cases[case][0]
            self.assertEqual(report['reason'],reason,case)
            self.assertNotIn(TAKEOFF,report['controls'])

    def test_payload_loss_and_double_holding_are_terminal(self):
        slip = self.cases['slip'][0]
        self.assertEqual((slip['last'],slip['last_steps'],slip['invalidations']), (CRUISE,17,1))
        self.assertNotIn(LAND,slip['controls'])
        other = self.cases['double_holder'][0]
        self.assertEqual((other['last'],other['invalidations']),(UNLOAD,1))
        self.assertNotIn(PLACE, other['controls'])

    def test_conflicts_unknown_while_confirmed_miss_fails(self):
        for case in ('blocked_probe','native_conflict','unreadable'):
            report = self.cases[case][0]
            self.assertEqual((report['status'],report['retries']), ('unknown',3))
        report = self.cases['temporary_occlusion'][0]
        self.assertEqual((report['last_steps'],report['retries']),(22,2))
        self.assertEqual(self.cases['drop_at_goal'][0]['status'],'failed')

    def test_finalizer_rereads_all_through_host_path(self):
        for case in ('normal','skill-budget','task-budget','slip','native_conflict','recorded_jump'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                mock_output(root,case)
                proc = subprocess.run([sys.executable,'-B',str(HERE/'finalize.py'),'--mode','all',
                                       '--output',folder,'--exit-code','0'],capture_output=True,
                                      env=dict(os.environ, PYTHONPATH=str(ROOT)))
                result = json.loads((root/'result.json').read_text(encoding='utf-8'))
                self.assertTrue(result['t2_feedback']['verified'], (proc.stderr,result.get('t2_feedback')))
                self.assertTrue(result['t3_verification']['verified'])
                self.assertTrue(result['t4_evidence']['verified'], result['t4_evidence'])
                page = (root/'evaluation/review.html').read_text(encoding='utf-8')
                self.assertEqual(page.count('<article '), result['t4_evidence']['commands'])
                self.assertIn('../planner/rgb/0001-before.png', page)
                self.assertIn('合成画面', page)
                self.assertEqual(result['t4_evidence']['commands'], result['t2_feedback']['skills'])
                self.assertEqual(result['t4_evidence']['task_steps'], result['t3_verification']['task_steps_used'])
                self.assertEqual(proc.returncode, int(case in ('slip','native_conflict','recorded_jump')))
                if case == 'recorded_jump':
                    text = (root/'feedback.txt').read_text(encoding='utf-8')
                    self.assertIn('max_bind_shift_mm: 94.136',text)
                    self.assertIn('bound_diameter_mm: 85.523',text)
                if case in ('task-budget','skill-budget'):
                    label = 'not_evaluated' if case=='task-budget' else 'not_arrived'
                    self.assertEqual(result['t3_verification']['arrivals'],{label:1})
                    self.assertFalse((root/'goal.json').exists())
                if case == 'task-budget':
                    text = (root/'feedback.txt').read_text(encoding='utf-8')
                    for field in ('failure_phase: pre_execution','operation_started: False','execution_started: False'):
                        self.assertIn(field,text)

    def test_camera_damage_blocks_passing_without_erasing_goal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mock_output(root, 'normal')
            (root/'planner/rgb/0001-before.png').write_bytes(b'broken')
            proc = subprocess.run([sys.executable,'-B',str(HERE/'finalize.py'),'--mode','all',
                                   '--output',folder,'--exit-code','0'],capture_output=True,
                                  env=dict(os.environ, PYTHONPATH=str(ROOT)))
            result = json.loads((root/'result.json').read_text(encoding='utf-8'))
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(result['status'], 'evidence_unverified')
            self.assertEqual(result['physical_status'], 'goal_verified')
            self.assertFalse(result['t4_evidence']['verified'])
            self.assertTrue(result['t3_verification']['verified'])

    def test_cpu_reobserve_is_private_and_recovered(self):
        from t4_audit import audit as audit_t4
        with tempfile.TemporaryDirectory() as folder:
            mock_output(folder, 'temporary_occlusion')
            report = audit_t4(folder)
            self.assertTrue(report['verified'])
            self.assertEqual(report['observation_restored'], 1)

    def test_probe_cannot_pass_with_one_frozen_camera(self):
        import validate
        import numpy as np
        from unittest.mock import patch, Mock
        sequence = iter([1, 2, 3, 3, 4, 5])
        camera = Mock()
        camera.capture.side_effect = lambda name: dict(camera_id=name, frame_id=next(sequence),
                                                       rgb=np.zeros((8,8,3),dtype=np.uint8))
        with tempfile.TemporaryDirectory() as folder, patch.object(validate,'OUT',Path(folder)):
            report = validate.probe_cameras(camera)
            self.assertFalse(report['verified'])
            self.assertEqual(len(list(Path(folder).glob('probe*.png'))), 2)
            self.assertEqual(len(report['cameras']), 3)

    def test_production_cooperate_including_goal_files_and_guarded_steps(self):
        import contextlib
        import io
        import runpy
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from t3_trials import Plant, SCENE, PUBLISHER
        import validate
        plant = Plant('normal')
        for name, agent in plant.agents.items():
            agent.name = name
        env = NS(agents=list(plant.agents.values()))
        task = NS(**runpy.run_path(str(ROOT/'tasks/defaults_Merom_1_int_Task1.py')))
        state = dict(SCENE['actions'][0]['before'],wicker_basket_dgkhyn_0=[0]*7,
                     breakfast_table_skczfi_0=[0]*7)
        modules = dict(haskillset=NS(SkillSet=lambda *args:plant),
                       tasks=NS(defaults_Merom_1_int_Task1=task))
        loader, batch = validate.load_translator, validate.run_batch
        def dispatch(runner, command, agents, emit, index, j, gate):
            current = SCENE['actions'][index-1]
            row = (SCENE['skills'][plant.begin] if plant.begin < 21 else
                   dict(agent='franka_0',skill=GOAL,steps=20))
            plant.select(row)
            result = batch(runner, command, agents, emit, index, j, gate)
            state.update(current['after'])
            return result
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            root = Path(folder)
            stack.enter_context(patch.dict(sys.modules,modules))
            stack.enter_context(patch.dict(os.environ,COHERENT_TASK_STEPS='984',
                COHERENT_FEEDBACK_LOG=str(root/'feedback-t2.jsonl'),
                COHERENT_EXECUTION_LOG=str(root/'execution-t1.jsonl')))
            stack.enter_context(patch.multiple(validate, OUT=root, run_batch=dispatch,
                load_translator=lambda getter:loader(getter,PUBLISHER),
                world_state=lambda *args:dict(state),native=lambda:{'invalid_physx_transforms':{}}))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            import numpy as np
            from t4_audit import audit as audit_t4
            from t4_contract import CAMERA_PREFIX, FRAME_SOURCES
            counter = iter(range(1, 200))
            camera = NS(diagnostics={name:dict(frame_source=FRAME_SOURCES[0]) for name in plant.agents},
                        capture=lambda name: dict(frame_id=next(counter), camera_id=CAMERA_PREFIX+name,
                        rgb=np.arange(48*64*3,dtype=np.uint8).reshape(48,64,3)))
            plant.binding_diagnostics = lambda: dict(contacts=[])
            stack.enter_context(patch('t3_observation.Live', return_value=plant))
            ok = validate._execute_itinerary(NS(sim=NS(step=plant.step)), env,
                NS(skill_steps=1200,skill_seconds=120), camera, fixture_state=validate.world_state)
            vision = audit_t4(root)
            self.assertTrue(vision['verified'], vision)
            self.assertEqual(vision['task_steps'], 984)
            self.assertTrue(ok)
            rows = [json.loads(l) for l in (root/'events.jsonl').read_text(encoding='utf-8').splitlines()]
            ends = [e for e in rows if e['event']=='skill_end']
            self.assertEqual(plant.steps,984)
            self.assertEqual(len(ends),22)
            self.assertTrue(audit(root,ends,dict(status='goal_verified'))['verified'])
            self.assertEqual(len((root/'execution-t1.jsonl').read_bytes().splitlines()),22)

    def test_host_rejects_mutated_window_and_wrong_step_sum(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mock_output(root,'normal')
            ends = [json.loads(l) for l in (root/'events.jsonl').read_text(encoding='utf-8').splitlines()]
            result = dict(status='goal_verified')
            self.assertTrue(audit(root,ends,result)['verified'])
            ends[0]['info']['task_steps_used'] += 1
            with self.assertRaises(ValueError):
                audit(root,ends,result)
            ends[0]['info']['task_steps_used'] -= 1
            goal = ends[-1]['info']['goal_checks']
            goal['apple_rigid_samples'].pop()
            (root/'goal.json').write_text(json.dumps(goal),encoding='utf-8')
            with self.assertRaises(ValueError):
                audit(root,ends,result)


if __name__ == '__main__':
    unittest.main()
