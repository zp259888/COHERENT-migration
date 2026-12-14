"""Bounded action batches, independent of Isaac imports (Python 3.7+).

One tick is one completed call to the supplied physics step, not a wall-clock
second. Initialization has its own finite budget; task_steps is never reset
between action batches. Native simulator/IK calls must themselves return.
"""
import copy
import json
import os

import numpy as np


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
    def __init__(self, skillset, step, policy=None, record=None):
        self.skillset, self.step = skillset, step
        self.policy = policy or ExecutionPolicy.from_environment()
        self.task_steps = 0
        self.record = record or (lambda event: None)

    def run(self, actions):
        """Members of one batch are independent; later dependent batches are gated upstream."""
        commands = copy.deepcopy({name: cmd for name, cmd in actions.items() if cmd})
        if not commands:
            raise ValueError("Empty action batch")
        results = {name: {} for name in self.skillset.agents_dict}
        active, used, last, anchors, latest = set(commands), {}, {}, {}, {}
        for name in commands:
            used[name] = last[name] = 0
            self.skillset.begin_command(name)

        def finish(name, success, info, reason=None, source=None):
            info = dict(info)
            info.update(status=("succeeded" if success else "failed"),
                        skill_steps_used=used[name], task_steps_used=self.task_steps,
                        skill_budget=self.policy.skill_steps, task_budget=self.policy.task_steps,
                        budget_remaining=max(0, self.policy.task_steps-self.task_steps))
            if reason:
                info.update(reason=reason, limit_source=source)
                if source in ("skill_budget", "global_task_budget"):
                    info["status"] = "timeout"
            elif not success:
                info.setdefault("reason", "skill_failed")
                info.setdefault("limit_source", None)
            try:
                self.skillset.end_command(name, success)
            except Exception as error:
                success = False
                info.update(status="failed", reason="cancellation_exception", detail=str(error))
            results[name] = {"has_result": True, "success": bool(success), "info": info}
            active.remove(name)
            self.record(dict(agent=name, skill=commands[name][0], **results[name]))

        while active:
            # Global budget wins ties and prevents issuing any further control command.
            for name in sorted(active):
                if self.task_steps >= self.policy.task_steps:
                    finish(name, False, latest.get(name, {}), "budget_exhausted", "global_task_budget")
                elif used[name] >= self.policy.skill_steps:
                    finish(name, False, latest.get(name, {}), "budget_exhausted", "skill_budget")
            if not active:
                break
            pending = {}
            for name in sorted(active):
                try:
                    func, args = commands[name]
                    if func.startswith("_") or args.get("agent_name", name) != name:
                        raise ValueError("Invalid skill or agent")
                    args["agent_name"] = name
                    done, success, info = getattr(self.skillset, func)(**args)
                    if success and not done:
                        raise ValueError("success requires done")
                    if "waypoint_ind" in args:
                        args["waypoint_ind"] = info.get("waypoint_ind", args["waypoint_ind"])
                    pending[name] = (done, success, info)
                    latest[name] = dict(info)
                except Exception as error:
                    finish(name, False, {"reason": "skill_exception", "detail": str(error)})
            if not pending:
                continue
            try:
                for name in self.skillset.agents_dict:
                    if name not in active:
                        self.skillset.hold_agent(name)
                self.skillset.attach()
                self.step()
                self.task_steps += 1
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
                if done:
                    finish(name, success, info)
                    continue
                try:
                    sample = np.asarray(self.skillset.progress_sample(name), dtype=float)
                    if not np.isfinite(sample).all():
                        raise ValueError("Nonfinite progress sample")
                    signature = (info.get("phase"), info.get("waypoint_ind"))
                    anchor = anchors.get(name)
                    if (anchor is None or signature != anchor[0] or sample.shape != anchor[1].shape
                            or np.linalg.norm(sample-anchor[1]) >= self.policy.progress_epsilon):
                        anchors[name] = (signature, sample.copy())
                        last[name] = used[name]
                    elif used[name]-last[name] >= self.policy.stall_steps:
                        finish(name, False, info, "no_progress", "skill_no_progress")
                except Exception as error:
                    finish(name, False, {"reason": "progress_observation_failed", "detail": str(error)})
        return results


def append_execution_event(event):
    path = os.environ.get("COHERENT_EXECUTION_LOG", "execution-t1.jsonl")
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
