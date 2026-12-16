"""Host-side cross-check. Only uses stdlib and the shipped acceptance contract."""
import json
import math

from t3_config import POLICY, POLICY_HASH, VERSION
from t3_goal import assess_goal, stability


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_handover(proof):
    trace = proof['binding_trace']
    limits = POLICY['basket']
    check(proof['stage_before'] == 'arm_clear' and proof['stage_after'] == 'loaded' and
          proof['arm_clearance_m'] >= POLICY['arrival']['arm_clearance_m'] and
          proof['free_frames'] >= limits['stable_frames'] and
          0. <= proof['free_diameter_m'] <= limits['stable_diameter_m'], 'Tray armed too early')
    check(len(trace) == limits['stable_frames']+1 and trace[0]['phase'] == 'before_bind' and
          trace[0]['apple_local_m'] == proof['before_bind_m'] and
          all(row['phase'] == 'bound' for row in trace[1:]), 'Incomplete binding trace')
    lower, upper = proof['basket']['lower_m'], proof['basket']['upper_m']
    points = [row['apple_local_m'] for row in trace]
    check(len(lower) == len(upper) == 3 and
          all(len(p) == 3 and all(math.isfinite(x) and low <= x <= high
              for x,low,high in zip(p,lower,upper)) for p in points) and
          all(row['inside'] is True for row in trace), 'Off-tray sample during binding')

    def distance(a,b):
        return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))

    shift = max(distance(p,points[0]) for p in points[1:])
    spread = max(distance(p,q) for p in points[1:] for q in points[1:])
    check(shift <= limits['max_bind_shift_m'] and spread <= limits['stable_diameter_m'] and
          abs(shift-proof['max_bind_shift_m']) < 1.e-7 and abs(spread-proof['bound_diameter_m']) < 1.e-7,
          'Inconsistent binding motion')
    return dict(arm_clearance_m=proof['arm_clearance_m'], max_shift_m=shift, diameter_m=spread,
                samples=len(points)-1)


def audit(root, skills, result):
    budget = json.loads((root/'execution-budget.json').read_text(encoding='utf-8'))
    check(json.loads((root/'t3-policy.json').read_text(encoding='utf-8')) == POLICY,
          'Acceptance settings do not match the bundled policy')
    stage, total = 'initial', 0
    arrivals, operations, handover = {}, [], None
    for row in skills:
        info, name = row['info'], row['skill']
        proof = info['verification']
        check(proof['verifier'] == VERSION and proof['config_sha256'] == POLICY_HASH and
              budget['config_sha256'] == POLICY_HASH and row['episode_id'] == budget['episode_id'],
              'Wrong acceptance version or episode')
        count = info['skill_steps_used']
        check(type(count) is int and 0 <= count <= budget['skill_steps'] and
              info['skill_budget'] == budget['skill_steps'] and info['task_budget'] == budget['task_steps'],
              'Skill budget mismatch')
        total += count
        check(total == info['task_steps_used'] and total <= budget['task_steps'] and
              info['budget_remaining'] == budget['task_steps']-total, 'Unaccounted physics step')
        check(proof['stage_before'] == stage, 'Broken handover history')
        if name == 'quadrotor_set_attached_prim_path' and row['success']:
            handover = check_handover(proof)
        if name == 'quadrotor_takeoff':
            check(handover is not None, 'Takeoff without binding evidence')
        stage = proof['stage_after']
        if 'arrival' in proof:
            grade = proof['arrival']
            arrivals[grade] = arrivals.get(grade, 0)+1
        if info['operation_started']:
            arrival = proof['arrival_steps']
            available = min(budget['skill_steps']-arrival, budget['task_steps']-total+count-arrival)
            check(proof['operation_budget_at_start'] == available and info['operation_steps'] == count-arrival
                  and 0 <= info['operation_steps'] <= available and info['execution_started'] is True,
                  'Inconsistent operation accounting')
            operations.append(dict(skill=name, arrival_steps=arrival, available=available,
                                   used=info['operation_steps']))
        else:
            check(info['operation_steps'] == 0, 'Unstarted operation charged')
        if count == 0 and info.get('limit_source') == 'global_task_budget':
            check(info['phase'] == 'pre_execution' and not info['execution_started']
                  and not info['operation_started'], 'Spurious start after task budget exhaustion')
            check(proof.get('arrival') == 'not_evaluated',
                  'Unattempted command received an arrival outcome')
    if result['status'] == 'goal_verified':
        check(handover is not None and stage == 'goal_verified' and name == 'franka_verify_apple_goal' and
              count >= POLICY['stability']['window_samples'], 'Missing budgeted final observation')
        goal = json.loads((root/'goal.json').read_text(encoding='utf-8'))
        check(goal == info['goal_checks'] and goal['within_budget'] is True and
              goal['budget_remaining'] == budget['task_steps']-total and
              goal['carry_joint_present'] is False and goal['goal_conditions_met'] is True and
              stability(goal['apple_rigid_samples'])['stable'] and assess_goal(goal)['goal_conditions_met'],
              'Final evidence cannot independently establish success')
    if result['status'] == 'budget_verified':
        expected = {'skill-budget':'skill_budget', 'task-budget':'global_task_budget'}
        check(info['status'] == 'timeout' and info['reason'] == 'budget_exhausted'
              and info['limit_source'] == expected[budget['case']], 'Wrong budget limit')
        check(total == budget['task_steps'] if budget['case'] == 'task-budget'
              else count == budget['skill_steps'], 'Limit not reached')
    return dict(verified=True, verifier=VERSION, stage=stage, task_steps_used=total, handover=handover,
                task_steps_remaining=budget['task_steps']-total, arrivals=arrivals, operations=operations)
