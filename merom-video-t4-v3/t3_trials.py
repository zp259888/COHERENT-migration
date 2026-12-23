"""Deterministic CPU experiment. No Isaac, native ROS or video.

T2 supplied terminal poses, timing, contact traces and final probe. Between
those measurements this plant models interpolation, holder and fault changes.
Use the production Translator, ExecutionRunner, MeromVerifier and feedback gate.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'OmniGibson'/'Benchmark'
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
import validate
from execution_runtime import ExecutionRunner, ExecutionPolicy
from feedback_protocol import FeedbackGate, ready, replay
from skill_verifier import (MeromVerifier, PICK, LOAD, BIND, TAKEOFF, CRUISE, LAND,
                            UNLOAD, RELEASE, PLACE, GOAL)
from t1_adapter import run_batch, SkillFailure
from t3_config import VERSION, POLICY_HASH, POLICY
from t3_observation import DOG, ARM, UAV, TRAY, APPLE, rotation, basket_frame
from t3_goal import stability
from test_t1_execution import Agent

SCENE = json.loads((HERE/'t2_normal_fixture.json').read_text(encoding='utf-8'))
# Match each T2 measurement to its skill, not to its old slot. The normal
# CPU fixture preserves recorded timing and does not simulate extra IK ticks.
recorded = SCENE['skills']
i = next(j for j,item in enumerate(recorded) if item['skill'] == BIND)
assert recorded[i+1]['skill'] == 'aliengo_arm_move_with_waypoints'
recorded[i:i+2] = [recorded[i+1],recorded[i]]
BINDING = json.loads((HERE/'t3_v1_binding_fixture.json').read_text(encoding='utf-8'))
PUBLISHER = ROOT/'ros2_hademo_ws/src/hademo_nodes/hademo_nodes/action_publisher.py'
TASK = validate.TASK
CASES = ('normal', 'task-budget', 'skill-budget', 'unreachable', 'empty', 'no_lift',
         'off_center', 'not_released', 'stale_sender', 'unsettled', 'arm_conflict',
         'binding_jump', 'slip', 'double_holder', 'wrong_pose', 'blocked_probe',
         'drop_at_goal', 'native_conflict', 'temporary_occlusion', 'unreadable',
         'goal-budget', 'exact-budget', 'recorded_jump', 'slide_on_return', 'blocked_at_bind')


class Plant:
    def __init__(self, case):
        self.case = case
        self.agents = self.agents_dict = {a: Agent() for a in [DOG, UAV, ARM]}
        self.agents[UAV].active = False
        self.agents[DOG].default_begin_to_move_height = .4
        self.agents_memory_dict = {a: {} for a in self.agents}
        self._pick_states = {}
        self.holder = None
        self.local = np.array([0., 0., .007])
        self.fruit = np.array(SCENE['actions'][0]['before']['apple_agveuv_0'][:3])
        self.verifier = MeromVerifier(self, self)
        self.controls, self.steps, self.invalidations, self.begin = [], 0, 0, 0
        self.fn, self.probes = '', 0
        self.row = {}
        self.at = 0
        self.rest_reads = 0
        self.drone = np.array([1.775, 7., .045])

    def begin_command(self, name):
        self.begin += 1
        self._pick_states.pop(name, None)
        self.agents_memory_dict[name].clear()

    def end_command(self, name, success):
        if not success and self._pick_states.get(name, {}).get('attached'):
            self.set_holder(None)

    def hold_agent(self, name): pass
    def _refresh_hold_anchor(self, name): pass
    def attach(self): pass
    def progress_sample(self, name): return [self.at*.002]
    def step(self):
        self.steps += 1
        if self.fn == BIND and self.at and self.case == 'recorded_jump':
            self.local = np.array(BINDING['after_m'][self.bind_read])
            self.bind_read += 1
        if (self.case == 'slide_on_return' and self.fn == 'aliengo_arm_move_with_waypoints'
                and self.verifier.stage == 'released_in_tray' and self.at == 3):
            self.local[1] += .017
        if self.fn == CRUISE and self.at == 17 and self.case == 'slip':
            self.local[0] += .08
        if self.fn == LAND and self.at == self.row['steps']:
            self.drone = np.array([-.65, 7.42, .83])

    def set_holder(self, name):
        self.holder = name
        for key, agent in self.agents.items():
            agent.attached_prim_list = [APPLE] if key == name else []

    def owner(self):
        if self.case == 'stale_sender' and self.fn == BIND:
            return DOG
        if self.case == 'double_holder' and self.fn == UNLOAD and self.holder == ARM:
            return 'inconsistent'
        return self.holder

    def invalidate(self):
        self.set_holder(None)
        self.invalidations += 1

    def offset(self, name): return np.array([0., 0., -.07])
    def apple(self): return self.fruit.copy()
    def reach(self, name, target):
        if self.fn == PICK and self.case == 'unreachable':
            return 1.2
        before = SCENE['actions'][self.row['action']-1]['before'][name]
        base = before[7:10] if name == DOG else before[:3]
        return float(np.linalg.norm(np.asarray(target)-base))

    def target(self): return [-.553, 7.782, .839]
    def support(self): return [TRAY]

    def basket(self):
        self.rest_reads += 1
        if self.case == 'unreadable' and self.fn == LOAD:
            raise ValueError('occluded')
        p = self.drone+[0., 0., .129]
        if self.fn == LOAD and self.case == 'unsettled':
            p[0] += .02*(self.rest_reads % 2)
        q = [0., 0., 0., 1.] if self.fn in (CRUISE, LAND, UNLOAD) else [.70710678, 0., 0., .70710678]
        fruit = p+rotation(q).apply(self.local)
        return basket_frame(fruit, p, q, [[-.25307104,-.14442876,-.16070002],
                                         [.24870068,.14538775,-.16069727]], .16753182, [.3,.45,.15])

    def sample(self):
        return dict(valid=True, position_m=[-.5654, 7.7806, .83885],
                    linear_velocity_m_s=[0.,0.,0.], angular_velocity_rad_s=[0.,0.,0.])

    def goal(self, samples):
        self.probes += 1
        result = dict(stability(samples), released=self.holder is None, carry_joint_present=False,
                      inside=False, on_top=False, apple_rigid_samples=list(samples),
                      basket_probe=dict(SCENE['probe']))
        if self.case == 'blocked_probe' or (self.case == 'temporary_occlusion' and self.probes <= 2):
            result.pop('basket_probe')
            result['basket_probe_error'] = 'occluded'
        elif self.case in ('native_conflict', 'drop_at_goal'):
            result['basket_probe']['xy_error_m'] = .16
            result['inside'] = self.case == 'native_conflict'
        return result

    def select(self, row):
        self.row, self.fn, self.at = row, row['skill'], 0
        if self.fn == BIND and self.case == 'recorded_jump':
            self.bind_read = 0
            self.local = np.array(BINDING['before_m'])
        if self.fn == BIND and self.case == 'blocked_at_bind':
            self.agents[DOG].position = self.drone + [0., 0., .2]
        if self.fn == TAKEOFF and self.case == 'arm_conflict':
            self.agents[DOG].position = self.drone + [0., 0., .2]
        setattr(self, self.fn, self.control)

    def control(self, agent_name, **args):
        self.at += 1
        if self.at == 1:
            self.controls.append(self.fn)
        if self.fn == GOAL:
            return False, False, dict(phase='goal_verification')
        if self.at < self.row['steps']:
            # First close/lower/descend ticks from the T2 normal progress trace.
            start, phase = {PICK:(142,'close'), LOAD:(19,'lower'), UNLOAD:(45,'close'),
                            PLACE:(30,'descend')}.get(self.fn, (0, 'approach'))
            return False, False, dict(phase=phase if self.at >= start else 'approach')
        agent = self.agents[agent_name]
        pose = self.row['motion_after']
        agent.orientation = np.array(pose['orientation_wxyz'])
        agent.position = agent.base_position = np.array(pose['position'])
        info = dict(phase='verify')
        if self.case == 'wrong_pose' and self.fn == 'aliengo_dog_move_with_waypoints':
            agent.base_position[0] += .05
        if self.fn in (PICK, UNLOAD):
            proof = self.row['contact']
            info.update(verified_contact=dict(both_fingers=self.case != 'empty', frames=2,
                        touching_fingers=proof['touching_fingers'],
                        gap_m=proof.get('gap_m', proof.get('contact_distance_m')),
                        finger_travel_m=sum(proof.get('finger_travel_m', []))),
                        verification_frames=5, lift_height=self.row['lift'])
            self.set_holder(agent_name)
            start = self.fruit.copy()
            if self.case != 'no_lift':
                self.fruit[2] += self.row['lift']
            self._pick_states[agent_name] = dict(attached=True, start_object=start,
                                                   relative=self.fruit-agent.position)
        elif self.fn == LOAD:
            self.agents_memory_dict[DOG]['placement'] = dict(phase='verify_release')
            if self.case != 'not_released':
                self.set_holder(None)
            self.fruit = np.array(self.row['apple_m'])
            if self.case == 'off_center':
                self.local[0] = .09
            info['release_verification_frames'] = 5
        elif self.fn == BIND:
            self.set_holder(UAV)
            self.local = np.array([-.022, -.003, .035 if self.case != 'binding_jump' else .09])
        elif self.fn == TAKEOFF:
            agent.active = True
            self.agents_memory_dict[UAV]['takeoff_goal'] = (agent.base_position.copy(), agent.orientation.copy())
        elif self.fn == LAND:
            agent.active = False
            self.local = np.array([-.0175, -.0035, .0469])
            self.fruit = np.array(SCENE['actions'][6]['after']['apple_agveuv_0'][:3])
        elif self.fn == PLACE:
            self.agents_memory_dict[ARM]['container_place'] = dict(phase='verify_release')
            self.set_holder(None)
        return True, True, info


def trial(case, output=None, evidence_root=None):
    plant = Plant(case)
    policy = ExecutionPolicy(skill_steps=1 if case == 'skill-budget' else 1200,
        task_steps={'task-budget':1, 'goal-budget':983, 'exact-budget':984}.get(case, 20000))
    runner = ExecutionRunner(plant, plant.step, policy)
    if evidence_root is not None:
        from t4_evidence import Evidence

        class ProbeCamera:
            seq = 0
            def capture(self, name):
                self.seq += 1
                rgb = np.zeros((60, 80, 3), dtype=np.uint8)
                rgb[:, :10+self.seq%50] = 128
                return dict(rgb=rgb, camera_id='mock_'+name, frame_id=self.seq)

        runner.evidence = Evidence(evidence_root, ProbeCamera(),
            lambda _: dict(source='cpu', apple=plant.apple(), holder=plant.owner()),
            lambda _: None)
    rows, terminals = [], []
    gate = FeedbackGate(TASK, rows.append)
    gate.receive(ready(TASK))
    state = dict(wicker_basket_dgkhyn_0=[0]*7, breakfast_table_skczfi_0=[0]*7)
    task = NS(**runpy.run_path(str(ROOT/'tasks/defaults_Merom_1_int_Task1.py')))
    with patch.dict(sys.modules, {'tasks': NS(defaults_Merom_1_int_Task1=task)}):
        translator, plan = validate.load_translator(lambda:state, PUBLISHER)
    def log(kind, **fields):
        if kind == 'skill_end':
            terminals.append(dict(event=kind, **fields))
    try:
        for i, action in enumerate(plan, 1):
            recorded = SCENE['actions'][i-1]
            assert list(action) == recorded['action']
            state.update(recorded['before'])
            with contextlib.redirect_stdout(io.StringIO()):
                batches = translator.translate(action)
            for j, batch in enumerate(batches, 1):
                name, (fn, args) = next((k,v) for k,v in batch.items() if v)
                row = (SCENE['skills'][len(terminals)] if fn != GOAL else
                       dict(agent=ARM, skill=GOAL, steps=20))
                assert (name, fn) == (row['agent'], row['skill'])
                plant.select(row)
                run_batch(runner, batch, plant.agents, log, i, j, gate)
        if plant.verifier.stage != 'goal_verified':
            raise AssertionError('Unverified end of commands')
        gate.finish_plan()
    except SkillFailure:
        pass
    replayed = replay(rows)
    end = terminals[-1]
    info = end['info']
    report = dict(case=case, status=info['status'], last=end['skill'], steps=runner.task_steps,
                  last_steps=info['skill_steps_used'], reason=info.get('reason'), phase=info['phase'],
                  operation_started=info['operation_started'], execution_started=info['execution_started'],
                  plan_complete=replayed['plan_complete'], halted=replayed['halted'],
                  arrival=info['verification'].get('arrival'),
                  stage=plant.verifier.stage, controls=plant.controls, invalidations=plant.invalidations,
                  retries=info['verification']['extra_observations'])
    assert plant.steps == runner.task_steps == sum(t['steps'] for t in terminals)
    if output:
        folder = Path(output)/case
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/'terminals.jsonl').open('w',encoding='utf-8') as stream:
            for row in terminals:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    return report, terminals, rows


def mock_output(folder, case):
    # Exercise the same host audit as Docker. Never used by validate.py.
    report, terminals, rows = trial(case, evidence_root=folder)
    folder = Path(folder)
    def save(name, value):
        (folder/name).write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    for name, stream in [('events.jsonl', terminals), ('feedback-t2.jsonl', rows)]:
        (folder/name).write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in stream),
                                 encoding='utf-8')
    info = terminals[-1]['info']
    save('t3-policy.json', POLICY)
    save('execution-budget.json', dict(episode_id=terminals[-1]['episode_id'], case=case,
        skill_steps=info['skill_budget'], task_steps=info['task_budget'], config_sha256=POLICY_HASH))
    if 'goal_checks' in info:
        save('goal.json', info['goal_checks'])
    success = report['plan_complete']
    budget = case in ('skill-budget','task-budget')
    result = dict(status='goal_verified' if success else ('budget_verified' if budget else 'skill_failed'),
                  execution_completed=success, verifier=VERSION, case=case, exit_code=0 if success or budget else 1,
                  mock_cpu_only=True)
    if not success:
        row = next(row for row in reversed(rows) if row['message']['type'] == 'result')
        result.update(failure_skill=terminals[-1]['skill'],failure_agent=terminals[-1]['agent'])
        result['failure_result'] = row['message']['results'][terminals[-1]['agent']]
    save('result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    reports = [trial(case, args.output)[0] for case in CASES]
    result = dict(verifier=VERSION, policy_sha256=POLICY_HASH, source=SCENE['note'], cases=reports)
    (args.output/'summary.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    for item in reports:
        print(*(item[k] for k in ('case','status','last','steps','reason')))
