"""Bounded action batches, independent of Isaac imports (Python 3.7+).

One tick is one completed call to the supplied physics step, not a wall-clock
second. Initialization has its own finite budget; task_steps is never reset
between action batches. Native simulator/IK calls must themselves return.
"""
import copy
import json
import os

import numpy as np

from feedback_protocol import describe, feedback_item, frame, header
from t4_contract import PhysicsAdvanced, CameraUnavailable
from physical_agent_pose import PoseUnavailable


class ExecutionPolicy:
    def __init__(self, skill_steps=1200, task_steps=20000, stall_steps=240,
                 progress_epsilon=0.001, initialization_steps=1200):
        for value in (skill_steps, task_steps, stall_steps, initialization_steps):
            if isinstance(value, bool) or int(value) != value or value <= 0:
                raise ValueError("Execution budgets must be positive integers")
        if not np.isfinite(progress_epsilon) or progress_epsilon <= 0:
            raise ValueError("progress_epsilon must be positive")
        self.skill_steps = int(skill_steps)
        self.task_steps = int(task_steps)
        self.stall_steps = int(stall_steps)
        self.progress_epsilon = progress_epsilon
        self.initialization_steps = int(initialization_steps)

    @classmethod
    def from_environment(cls):
        return cls(**{key: int(os.environ.get(env, default)) for key, env, default in (
            ("skill_steps", "COHERENT_SKILL_STEPS", 1200),
            ("task_steps", "COHERENT_TASK_STEPS", 20000),
            ("stall_steps", "COHERENT_STALL_STEPS", 240),
            ("initialization_steps", "COHERENT_INIT_STEPS", 1200))})


class ExecutionRunner:
    def __init__(self, skillset, step, policy=None, record=None, evidence=None):
        self.skillset, self.step = skillset, step
        self.evidence = evidence
        self.policy = policy or ExecutionPolicy.from_environment()
        self.task_steps = 0
        self.record = record or (lambda event: None)

        self.progress_steps = int(os.environ.get("COHERENT_PROGRESS_STEPS", "30"))
        if self.progress_steps < 0:
            raise ValueError("Progress interval must be non-negative")

    def run(self, actions, context=None, emit=None, disconnected=None, recovery_for=None):
        """Members of one batch are independent; later dependent batches are gated upstream."""
        commands = copy.deepcopy({name: cmd for name, cmd in actions.items() if cmd})
        if not commands:
            raise ValueError("Empty action batch")
        results = {name: {} for name in self.skillset.agents_dict}
        active, used, last, anchors, latest = set(commands), {}, {}, {}, {}
        specs, phases = describe(commands), {}
        verifier = getattr(self.skillset, 'verifier', None)
        checks, initialized, started = {}, set(), set()
        observing, source_motion = {}, {}
        inspecting, held_views, deferred = {}, {}, {}
        if (verifier or self.evidence) and len(commands) != 1:
            raise ValueError("Merom apple ownership changes require sequential commands")
        if (emit or self.evidence) and not context:
            raise ValueError("Feedback requires a command identity")

        def sample(name, raw, status):
            info = dict(raw)
            info.update(status=status, skill_steps_used=used[name], task_steps_used=self.task_steps,
                        skill_budget=self.policy.skill_steps, task_budget=self.policy.task_steps,
                        budget_remaining=max(0, self.policy.task_steps-self.task_steps))
            info['execution_started'] = name in started
            if name in source_motion:
                info['source_observation'] = dict(source_motion[name])
            if name in held_views:
                info['held_observation'] = dict(held_views[name])
            if name not in started:
                info.setdefault('operation_started', False)
                info.setdefault('operation_steps', 0)
                info.setdefault('phase', 'pre_execution')
            else:
                info.setdefault('phase', 'execute')
            if name in checks:
                info = checks[name].details(info, used[name])
            return info

        def publish(kind, name, item):
            if disconnected and disconnected():
                return
            try:
                emit(frame(context, kind, {name: item}))
            except OSError:
                # TCP records the broken link. Cancel still-active members on the next tick.
                if not disconnected or not disconnected():
                    raise

        def progress(name, raw, event):
            if emit:
                item = feedback_item(name, specs[name], sample(name, raw, "running"), event)
                publish("progress", name, item)

        def finish(name, success, info, reason=None, source=None):
            status = "succeeded" if success else "failed"
            if info.get("status") in ("unknown", "timeout"):
                status, success = info["status"], False
            # Derive labels only after resolving the terminal status. A dispatch
            # that had no budget to start has no observed arrival outcome.
            if reason and source in ("skill_budget", "global_task_budget", "command_wall_seconds"):
                status, success = "timeout", False
            info = sample(name, info, status)
            if reason:
                info.update(reason=reason, limit_source=source)
            elif not success:
                info.setdefault("reason", {"unknown": "unconfirmed", "timeout": "skill_timeout"}
                                .get(info["status"], "skill_failed"))
                info.setdefault("limit_source", None)
            try:
                if name in initialized:
                    self.skillset.end_command(name, success)
                if (not success and name in checks and commands[name][0] == 'quadrotor_set_attached_prim_path'
                        and name in started and verifier.stage not in ('loaded', 'invalidated')):
                    verifier.invalidate_payload()
            except Exception as error:
                # end_command may itself re-enter begin_command. Keep both causes.
                info["cleanup_error"] = str(error)
                if success:
                    info.update(status="failed", reason="cancellation_exception", detail=str(error))
            try:
                item = feedback_item(name, specs[name], info, "terminal")
            except (ValueError, TypeError) as error:
                info = sample(name, dict(reason="invalid_feedback", detail=str(error)), "unknown")
                item = feedback_item(name, specs[name], info, "terminal")
            results[name] = item
            active.remove(name)
            if self.evidence:
                prediction = self.evidence.end(item)
                if getattr(self.evidence, 'control', False):
                    from t4_contract import VISUAL_SKILLS, visual_gate
                    if item['skill'] in VISUAL_SKILLS:
                        # Append only after evaluation has logged its independent result.
                        public = dict(item['evidence'], t4_visual=visual_gate(prediction))
                        item['evidence'] = item['info']['evidence'] = public
            self.record(dict(agent=name, **item, **(header(context) if context else {})))
            if emit and len(commands) > 1:
                publish("member_end", name, item)

        for name in commands:
            used[name] = last[name] = 0
            if verifier:
                checks[name] = verifier.command(name, *commands[name])
            if self.evidence:
                self.evidence.begin(context, name, specs[name]['skill'], self.task_steps, recovery_for)
            progress(name, {"phase": "pre_execution"}, "start")
            if self.task_steps >= self.policy.task_steps:
                finish(name, False, {}, "budget_exhausted", "global_task_budget")
                continue
            if getattr(self.evidence, 'control', False):
                if not self.evidence.prepare(commands[name][1]):
                    if getattr(self.evidence, 'needs_source_motion', False):
                        # Preparation never advances physics. Only this runner charges motion.
                        observing[name] = None
                        source_motion[name] = dict(status='pending', steps_used=0,
                            start_step=self.task_steps, rounds=[dict(status='pending',steps_used=0,
                                                                    start_step=self.task_steps)])
                    else:
                        finish(name, False, dict(status='unknown', reason='visual_precondition_blocked'))
                        continue
            try:
                initialized.add(name)
                self.skillset.begin_command(name)
            except Exception as error:
                finish(name, False, dict(reason="initialization_exception", detail=str(error)))

        while active:
            if disconnected and disconnected():
                for name in sorted(active):
                    finish(name, False, dict(latest.get(name, {}), status="unknown",
                                             reason="transport_disconnected"))
                break
            # Global budget wins ties and prevents issuing any further control command.
            for name in sorted(active):
                if self.task_steps >= self.policy.task_steps:
                    finish(name, False, latest.get(name, {}), "budget_exhausted", "global_task_budget")
                elif used[name] >= self.policy.skill_steps:
                    finish(name, False, latest.get(name, {}), "budget_exhausted", "skill_budget")
            if not active:
                break
            pending, held = {}, set()
            for name in sorted(active):
                try:
                    func, args = commands[name]
                    if func.startswith("_") or args.get("agent_name", name) != name:
                        raise ValueError("Invalid skill or agent")
                    args["agent_name"] = name
                    if name in observing:
                        from t4_franka_observe import ObserveMotion
                        from t4_handover import MAX_OBSERVE_STEPS
                        observation = source_motion[name]
                        record = observation['rounds'][-1]
                        if func != 'franka_pick' or name != 'franka_0':
                            record.update(status='blocked', reason='invalid_observer')
                        else:
                            if observing[name] is None:
                                observing[name] = ObserveMotion(self.skillset, name, mode='search',
                                    geometry=self.evidence.geometry, memory=list(self.evidence.search_memory))
                            update = observing[name].tick()
                            if hasattr(observing[name], 'trace'):
                                self.evidence.private.setdefault('observation_traces',{})[
                                    str(record['start_step'])] = observing[name].trace
                            record.update(status=update['status'], reason=update['reason'],
                                          motion=update)
                        observation.update(status=record['status'], reason=record['reason'],
                                           motion=record.get('motion',{}))
                        if record['status'] == 'running' and record['steps_used'] < MAX_OBSERVE_STEPS:
                            step_info = dict(phase='observe_source')
                            latest[name] = step_info
                            pending[name] = (False, False, step_info)
                            continue
                        if (record['status'] != 'ready' or not 0 < record['steps_used'] <= MAX_OBSERVE_STEPS
                                or record['motion'].get('steps') != record['steps_used']
                                or not .070 <= record['motion'].get('travel_m', 0) <= .13
                                or not record['motion'].get('stable_steps', 0) >= 3):
                            if record['status'] != 'blocked':
                                record.update(status='blocked', reason='observation_motion_unverified')
                            observation.update(status=record['status'],reason=record['reason'])
                            finish(name, False, dict(phase='observe_source', status='unknown',
                                                     reason='source_observation_blocked'))
                            continue
                        del observing[name]
                        # The precondition is decided again using only the new, paired RGB-D.
                        if not self.evidence.resume_source(args, self.task_steps):
                            if self.evidence.needs_source_motion:
                                observing[name] = None
                                observation['rounds'].append(dict(status='pending',steps_used=0,
                                                                  start_step=self.task_steps))
                                observation.update(status='pending',reason='another_view_required')
                                continue
                            finish(name, False, dict(phase='observe_source', status='unknown',
                                                     reason='visual_precondition_blocked'))
                            continue
                    if name in checks:
                        remaining = min(self.policy.skill_steps-used[name], self.policy.task_steps-self.task_steps)
                        decision = checks[name].before(used[name], remaining)
                        if decision is not None:
                            if decision[0]:
                                finish(name, False, decision[2])
                            else:
                                held.add(name)
                                latest[name] = dict(decision[2])
                                pending[name] = decision
                            continue
                    if name in inspecting:
                        if (name,func)==('aliengo_0','aliengo_arm_pick'):
                            from t4_dog_observe import ObserveMotion
                        elif (name,func)==('franka_0','franka_pick'):
                            from t4_franka_observe import ObserveMotion
                        else:
                            raise ValueError('Unsupported wrist observation')
                        from t4_handover import MAX_OBSERVE_STEPS
                        record = held_views[name]
                        if inspecting[name] is None:
                            lift=self.evidence.hand.endpoint
                            inspecting[name] = ObserveMotion(self.skillset, name, mode='inspect',
                                geometry=lift['geometry'],
                                context=(lift['rgb'],self.evidence.hand.fix))
                        update = inspecting[name].tick()
                        if hasattr(inspecting[name], 'trace'):
                            self.evidence.private.setdefault('observation_traces',{})[
                                str(record['start_step'])] = inspecting[name].trace
                        # Read at the current physics boundary. No extra physics
                        # tick, no contact identity or outcome goes to the model.
                        self.evidence.hand.inspect_sample(self.evidence,self.task_steps,update)
                        record.update(status=update['status'], reason=update['reason'], motion=update)
                        if update['status']=='running' and record['steps_used'] < MAX_OBSERVE_STEPS:
                            latest[name] = dict(phase='inspect_grip')
                            pending[name] = (False, False, latest[name])
                            continue
                        del inspecting[name]
                        if not (update['status']=='ready' and 0 < record['steps_used'] <= MAX_OBSERVE_STEPS
                                and update.get('steps')==record['steps_used']
                                and .020 <= update.get('travel_m', 0) <= .055
                                and update.get('stable_steps', 0) >= 3):
                            record['status']='blocked'
                            finish(name, False, dict(phase='inspect_grip', status='unknown',
                                                     reason='grip_observation_blocked'))
                            continue
                        # Only a fresh post-motion frame can resolve uncertainty.
                        # The pick was already completed. Charge the final hold tick,
                        # then recheck physical safety without dispatching a second pick.
                        self.evidence.hand.ready = True
                        pending[name] = deferred.pop(name)
                        continue
                    started.add(name)
                    done, success, info = getattr(self.skillset, func)(**args)
                    if not all(isinstance(flag, (bool, np.bool_)) for flag in (done, success)):
                        raise ValueError("Skill completion flags must be boolean")
                    if info.get("status") in ("unknown", "timeout", "failed"):
                        done, success = True, False
                    elif "status" in info and info["status"] != ("succeeded" if done else "running"):
                        raise ValueError("Contradictory skill status")
                    if success and not done:
                        raise ValueError("success requires done")
                    if "waypoint_ind" in args:
                        args["waypoint_ind"] = info.get("waypoint_ind", args["waypoint_ind"])
                    latest[name] = dict(info)
                    pending[name] = (done, success, info)
                except (PhysicsAdvanced, CameraUnavailable):
                    raise
                except PoseUnavailable as error:
                    finish(name, False, dict(latest.get(name, {}), status="unknown",
                                             reason=error.reason, pose_diagnostic=error.diagnostic))
                except Exception as error:
                    finish(name, False, dict(latest.get(name, {}), reason="skill_exception", detail=str(error)))
            if not pending:
                continue
            try:
                for name in self.skillset.agents_dict:
                    if name not in active:
                        self.skillset.hold_agent(name)
                self.skillset.attach()
                self.step()
                self.task_steps += 1
            except (PhysicsAdvanced, CameraUnavailable):
                raise
            except Exception as error:
                for name in sorted(active):
                    info = dict(latest.get(name, {}), reason="physics_step_exception", detail=str(error))
                    if isinstance(error, TimeoutError) and str(error) == "harness_command_wall_seconds":
                        finish(name, False, info, "command_wall_timeout", "command_wall_seconds")
                    else:
                        finish(name, False, info)
                break
            for name, (done, success, info) in pending.items():
                used[name] += 1
                if name in observing:
                    source_motion[name]['steps_used'] += 1
                    source_motion[name]['rounds'][-1]['steps_used'] += 1
                if name in inspecting and info.get('phase')=='inspect_grip':
                    held_views[name]['steps_used'] += 1
                # This boundary follows the actual physics tick. Never feed
                # skill status, contact reports or verifier state to selection.
                if getattr(self.evidence, 'wrist', None) is not None:
                    self.evidence.sample_wrist(self.task_steps, info.get('wrist_command'))
                if name in checks and name not in observing:
                    done, success, info = checks[name].after((done, success, info), used[name],
                        self.policy.task_steps-self.task_steps, held=name in held)
                    latest[name] = dict(info)
                if self.evidence and info.get('phase') == 'reobserve':
                    self.evidence.verifier_retry(self.task_steps)
                if done:
                    # Terminal clock only. No execution result or verifier payload
                    # crosses the visual interface. A physical failure forbids motion.
                    cycle = getattr(self.evidence, 'hand', None)
                    if cycle is not None and name not in held_views:
                        cycle.preview(self.evidence, self.task_steps)
                        if cycle.inspect:
                            held_views[name] = dict(status='pending', steps_used=0,
                                                    start_step=self.task_steps)
                            if success:
                                deferred[name] = (done, success, info)
                                inspecting[name] = None
                                continue
                            held_views[name].update(status='blocked',reason='execution_stopped')
                    finish(name, success, info)
                    continue
                try:
                    phase = info.get("phase") or "execute"
                    if phase != phases.get(name):
                        phases[name] = phase
                        progress(name, info, "phase")
                    elif self.progress_steps and used[name] % self.progress_steps == 0:
                        progress(name, info, "periodic")
                except (ValueError, TypeError) as error:
                    finish(name, False, dict(status="unknown", reason="invalid_feedback", detail=str(error)))
                    continue
                if info.get('phase') in ('reobserve', 'await_stability', 'verify_binding', 'goal_verification',
                                         'observe_source','inspect_grip'):
                    # These windows have their own limits and motion checks.
                    continue
                try:
                    observed = np.asarray(self.skillset.progress_sample(name), dtype=float)
                    if not np.isfinite(observed).all():
                        raise ValueError("Nonfinite progress sample")
                    signature = (info.get("phase"), info.get("waypoint_ind"))
                    anchor = anchors.get(name)
                    if (anchor is None or signature != anchor[0] or observed.shape != anchor[1].shape
                            or np.linalg.norm(observed-anchor[1]) >= self.policy.progress_epsilon):
                        anchors[name] = (signature, observed.copy())
                        last[name] = used[name]
                except PoseUnavailable as error:
                    finish(name, False, dict(info, status="unknown", reason=error.reason,
                                             pose_diagnostic=error.diagnostic))
                    continue
                except Exception as error:
                    finish(name, False, dict(info, reason="progress_observation_failed", detail=str(error)))
                    continue
                if used[name]-last[name] >= self.policy.stall_steps:
                    finish(name, False, info, "no_progress", "skill_no_progress")
        return results


def append_execution_event(event):
    path = os.environ.get("COHERENT_EXECUTION_LOG", "execution-t1.jsonl")
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
