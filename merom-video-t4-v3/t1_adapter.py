"""Direct container execution through one persistent T1 ExecutionRunner.

No ROS imports. Physics/video stepping belongs to Runner, not this adapter.
"""
from copy import deepcopy
import time

import numpy as np


def live_target_state(state, name, sample, meters_per_unit):
    """Use live target rigid-body world pose in the controller's native units.

    Other entities retain their existing representation. An unreadable target
    is an error, never a silent fallback to the authored parent transform.
    """
    if not sample.get('valid'):
        raise ValueError('Live target rigid body unavailable: '+str(sample.get('error')))
    if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError('Invalid stage units')
    position = np.asarray(sample['position_m'], dtype=float)
    quaternion = np.asarray(sample['quaternion_xyzw'], dtype=float)
    if (position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all()
            or not np.isfinite(quaternion).all() or abs(np.linalg.norm(quaternion)-1.0) > .02):
        raise ValueError('Invalid live target pose')
    updated = dict(state)
    updated[name] = (position/meters_per_unit).tolist()+quaternion.tolist()
    return updated


class SkillFailure(RuntimeError):
    def __init__(self, agent, skill, result):
        self.agent, self.skill, self.result = agent, skill, result
        super().__init__('{} {}: {}'.format(agent, skill, result.get('info', {})))


def run_batch(runner, batch, agent_map, emit, action_index, command_index, gate=None):
    from feedback_protocol import FeedbackGate, frame, ready
    if gate is None:
        gate = FeedbackGate("direct")
        gate.receive(ready("direct"))
    normalized = deepcopy(batch)
    active = [(name, value) for name, value in normalized.items() if value]
    if len(active) != 1:
        raise ValueError('Expected exactly one independent skill per demo batch')
    name, (function, arguments) = active[0]
    if name not in agent_map or not function.startswith(name.split('_')[0]+'_'):
        raise ValueError('Unknown agent/skill combination: '+name+'/'+function)
    arguments['agent_name'] = name
    from t4_contract import PICKS, VISUAL_SKILLS
    visual = getattr(runner.evidence, 'control', False) and function in VISUAL_SKILLS
    if visual and function in PICKS and 'waypoint_pos' in arguments:
        raise ValueError('Visual pick must not have a precomputed target')
    if 'waypoint_pos' in arguments or (visual and function in PICKS):
        if 'waypoint_pos' in arguments:
            arguments['waypoint_pos'] = np.asarray(arguments['waypoint_pos'], dtype=float).reshape(-1, 3)
        arguments['waypoint_ori'] = np.asarray(arguments['waypoint_ori'], dtype=float).reshape(-1, 4)
        # Preserve Translator's zero-based index; do not hide stale Translator output.
        if arguments.get('waypoint_ind') != 0:
            raise ValueError('New T1 commands must start at waypoint index zero')
    context = gate.dispatch(normalized, action_index, visual_required=visual)
    before = motion_sample(agent_map[name], function)
    emit('skill_begin', action=action_index, command=command_index, agent=name,
         skill=function, arguments=arguments, motion_before=before, **context)
    results = runner.run(normalized, context, gate.receive)
    decision = gate.receive(frame(context, "result", results))
    result = results[name]
    info = result.get('info', {})
    emit('skill_end', action=action_index, command=command_index, agent=name,
         skill=function, done=bool(result.get('has_result')), success=bool(result.get('success')),
         steps=info.get('skill_steps_used'), info=info, motion_before=before,
         motion_after=motion_sample(agent_map[name], function),
         classification=info.get('status', 'result_missing'), decision=decision, **context)
    if decision != 'advance':
        raise SkillFailure(name, function, result)
    return result


def motion_sample(agent, function=''):
    """Log base pose for locomotion, world FK for arms, with explicit sources."""
    try:
        base_motion = '_dog_' in function or function.startswith('quadrotor_')
        use_fk = hasattr(agent, 'get_ee_position_orientation') and not base_motion
        getter = agent.get_ee_position_orientation if use_fk else agent.get_curr_position_orientation
        position, orientation = getter()
        position, orientation = np.asarray(position, dtype=float), np.asarray(orientation, dtype=float)
        if not np.isfinite(position).all() or not np.isfinite(orientation).all():
            raise ValueError('Nonfinite pose sample')
        return {'valid': True, 'position': position.tolist(), 'orientation_wxyz': orientation.tolist(),
                'source': (getattr(agent, 'ee_pose_source', 'kinematic_fk_world') if use_fk
                           else getattr(agent, 'base_pose_source', 'robot_base_world'))}
    except Exception as error:
        return {'valid': False, 'error': repr(error)}


class StepGuard:
    """Wrap the already video-recorded step, without bypassing its hooks."""
    def __init__(self, step, inspect, emit, clock=time.monotonic):
        self.step, self.inspect, self.emit, self.clock = step, inspect, emit, clock
        self.deadline = None
        self.steps = 0

    def begin(self, seconds):
        self.deadline = self.clock()+seconds

    def __call__(self):
        if self.deadline is not None and self.clock() >= self.deadline:
            self.emit('COMMAND_WALL_TIMEOUT', message='Harness wall-clock limit, not a simulation-step budget')
            raise TimeoutError('harness_command_wall_seconds')
        value = self.step()
        self.steps += 1
        if self.steps == 1 or self.steps % 100 == 0:
            self.inspect()
        return value


def expected_budget_case(case, failure):
    source = {'skill-budget': 'skill_budget', 'task-budget': 'global_task_budget'}.get(case)
    info = failure.result.get('info', {})
    return bool(source and failure.result.get('has_result') and not failure.result.get('success')
                and info.get('status') == 'timeout' and info.get('reason') == 'budget_exhausted'
                and info.get('limit_source') == source)
