"""Shared T2 wire contract and single-in-flight scheduler. Python 3.7+, no ROS/Isaac."""
import json
import math
import os
import time
import uuid

VERSION = "2.0"
HEADER = ("schema_version", "task_name", "episode_id", "command_id", "subtask_id")
TERMINAL = ("succeeded", "failed", "timeout", "unknown")


def plain(value):
    """Freeze a sample before the next tick mutates any nested traces."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite feedback value")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Unsupported feedback value: " + type(value).__name__)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def ready(task, episode=None):
    return dict(type="ready", schema_version=VERSION, task_name=task,
                episode_id=episode or uuid.uuid4().hex, command_id="", subtask_id="")


def header(message):
    return {key: message[key] for key in HEADER}


def valid_header(message, command=True):
    return (message.get("schema_version") == VERSION and
            all(isinstance(message.get(k), str) and bool(message[k].strip())
                for k in (HEADER if command else HEADER[:3])) and
            (command or (message.get("command_id") == "" and message.get("subtask_id") == "")))


def describe(actions):
    expected = {}
    for name, command in actions.items():
        if command:
            skill, args = command
            target = {k: plain(args[k]) for k in ("attached_prim_path", "support_path",
                      "articulation_path", "waypoint_pos", "waypoint_ori") if k in args}
            # The legacy door command transports articulation_path in attached_prim_path.
            if "door_open" in skill and "articulation_path" in target:
                target["attached_prim_path"] = target.pop("articulation_path")
            expected[name] = dict(skill=skill, target=target)
    if not expected:
        raise ValueError("No active skills")
    return expected


def feedback_item(name, spec, info, event):
    """info remains the T1 diagnostic object. Only explicit evidence is planner-facing."""
    status = info["status"]
    progress = {k: info[k] for k in ("waypoint_ind", "verification_frames",
                "release_verification_frames", "contact_verification_frames") if k in info}
    return plain(dict(agent_or_group=name, skill=spec["skill"], target=spec["target"],
                      event=event, status=status, has_result=status in TERMINAL,
                      success=status == "succeeded", phase=info.get("phase") or "execute",
                      reason=info.get("reason") or "", completed_progress=progress,
                      sim_step=info["task_steps_used"], steps_used=info["skill_steps_used"],
                      budget_remaining=info["budget_remaining"], evidence=info.get("evidence", {}),
                      info=info))


def frame(context, kind, results):
    return dict(header(context), type=kind, results={k: v for k, v in results.items() if v})


def validate_item(name, spec, item, kind):
    if not isinstance(item, dict) or not isinstance(item.get("info"), dict):
        raise ValueError("Missing structured feedback")
    info = item["info"]
    event = item["event"]
    if kind == "progress":
        if event not in ("start", "phase", "periodic") or item["status"] != "running":
            raise ValueError("Invalid progress")
    elif event != "terminal" or item["status"] not in TERMINAL:
        raise ValueError("Invalid terminal")
    if (item["success"] is not (item["status"] == "succeeded") or
            item["has_result"] is not (kind != "progress")):
        raise ValueError("Inconsistent completion flags")
    if not all(isinstance(item[k], str) for k in ("phase", "reason", "skill")):
        raise ValueError("Invalid skill fields")
    if not isinstance(item["evidence"], dict) or not isinstance(item["completed_progress"], dict):
        raise ValueError("Invalid evidence")
    if not all(type(item[k]) is int for k in ("steps_used", "sim_step", "budget_remaining")):
        raise ValueError("Invalid step field")
    if not all(type(info[k]) is int and info[k] >= 0 for k in (
            "task_steps_used", "skill_steps_used", "task_budget", "skill_budget", "budget_remaining")):
        raise ValueError("Invalid counters")
    if (info["skill_steps_used"] > min(info["skill_budget"], info["task_steps_used"]) or
            info["task_steps_used"] + info["budget_remaining"] != info["task_budget"] or
            (item["success"] and not info["skill_steps_used"])):
        raise ValueError("Inconsistent step budget")
    if item != feedback_item(name, spec, info, event):
        raise ValueError("Feedback does not match dispatch or info")


def summary(message):
    """Display only. Never parse this text to decide whether to advance."""
    return " | ".join("{} {} {} {} {}".format(name, item["skill"], item["phase"],
                      item["status"], item["reason"]).rstrip()
                      for name, item in message.get("results", {}).items())


class FeedbackGate:
    """Bind to one episode. Exactly one complete successful batch releases the next."""
    def __init__(self, task, log=None, timeout=None, clock=time.monotonic):
        self.task, self.log, self.clock = task, log, clock
        self.timeout = float(timeout if timeout is not None else
                             os.getenv("COHERENT_FEEDBACK_TIMEOUT", "180"))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Invalid feedback timeout")
        self.session = self.current = self.last = self.deadline = None
        self.seen = set()
        self.halted = self.complete = False
        self.advanced = 0
        self.batch_start = self.task_budget = None
        self.last_step = {}
        self.finished = {}

    def _record(self, message, decision):
        if self.log and self.session:
            self.log(dict(message=message, decision=decision))
        return decision

    def dispatch(self, actions, subtask, visual_required=False):
        if not self.session:
            raise ValueError("Cannot dispatch before ready")
        request = dict(self.session, command_id=uuid.uuid4().hex,
                       subtask_id=str(subtask), type="dispatch", expected=describe(actions))
        if visual_required:
            request['visual_required'] = True
        return self._dispatch(request)

    def _dispatch(self, request):
        if self.halted or self.complete or self.current or not self.session:
            raise ValueError("Dispatch out of sequence")
        if (not valid_header(request) or request["task_name"] != self.task or
                request["episode_id"] != self.session["episode_id"] or
                request["command_id"] in self.seen or not request["expected"]):
            raise ValueError("Invalid dispatch")
        self.current = request
        self.seen.add(request["command_id"])
        self.last_step, self.finished = {}, {}
        self.deadline = self.clock() + self.timeout
        self._record(request, "sent")
        return header(request)

    def _halt(self, message):
        self.halted, self.last = True, message
        return self._record(message, "halt")

    def check_timeout(self):
        if (self.current and not self.halted and self.clock() >= self.deadline):
            return self.interrupt("feedback_timeout")
        return "idle"

    def interrupt(self, reason):
        if self.current and not self.halted:
            return self._halt(dict(header(self.current), type="interrupted",
                                   status="unknown", reason=reason))
        return "ignored"

    def receive(self, message):
        if self.halted or self.complete:
            return "ignored"
        kind = message.get("type")
        if kind == "ready":
            if not self.session and valid_header(message, False) and message["task_name"] == self.task:
                self.session = header(message)
                return self._record(message, "ready")
            return self._record(message, "ignored")
        if not self.current or any(message.get(k) != self.current[k] for k in HEADER):
            return self._record(message, "ignored")
        if kind == "disconnected":
            return self.interrupt("transport_disconnected")
        if kind not in ("progress", "member_end", "result"):
            return self._record(message, "ignored")
        expected = self.current["expected"]
        try:
            results = message["results"]
            if not isinstance(results, dict) or not results:
                raise ValueError("No active members")
            if kind == "result" and results.keys() != expected.keys():
                raise ValueError("Partial or unexpected batch")
            start, budget = self.batch_start, self.task_budget
            for name, item in results.items():
                validate_item(name, expected[name], item, kind)
                previous = self.last_step.get(name, -1)
                if kind != "result" and name in self.finished:
                    return self._record(message, "ignored")
                if kind == "progress" and item["steps_used"] <= previous:
                    return self._record(message, "ignored")
                origin = item["sim_step"] - item["steps_used"]
                if start is None:
                    start, budget = origin, item["info"]["task_budget"]
                if start != origin or budget != item["info"]["task_budget"]:
                    raise ValueError("Task clock or budget reset")
                if item["steps_used"] < previous:
                    raise ValueError("Regressed terminal")
                if name in self.finished and self.finished[name] != item:
                    raise ValueError("Contradictory member terminal")
        except (ValueError, KeyError, TypeError):
            if kind == "progress":
                return self._record(message, "ignored")
            self.halted = True
            self.last = dict(header(self.current), type="interrupted",
                             status="unknown", reason="invalid_terminal")
            return self._record(message, "invalid")
        self.batch_start, self.task_budget = start, budget
        self.last = message
        if kind != "result":
            for name, item in results.items():
                self.last_step[name] = item["steps_used"]
            if kind == "member_end":
                self.finished.update(results)
            self.deadline = self.clock() + self.timeout
            return self._record(message, "observe")
        if not all(item["status"] == "succeeded" for item in results.values()):
            return self._halt(message)
        if self.current.get('visual_required'):
            # Preserve physical status for independent evaluation. A missing,
            # stale, unconfirmed or wrong-scope visual verdict blocks dispatch.
            from t4_contract import FLIGHT, VISUAL_SKILLS
            for item in results.values():
                scope = 'payload_retention' if item['skill'] in FLIGHT else 'skill_outcome'
                if (item['skill'] not in VISUAL_SKILLS or
                        item['evidence'].get('t4_visual') != dict(
                            command_id=self.current['command_id'], state='succeeded', scope=scope)):
                    return self._halt(message)
        self.current = None
        self.batch_start = max(item["sim_step"] for item in results.values())
        self.advanced += 1
        return self._record(message, "advance")

    def finish_plan(self):
        if self.current or self.halted or self.complete or not self.advanced:
            raise ValueError("Plan did not finish")
        self.complete = True
        self._record(dict(self.session, type="plan_end"), "complete")


def journal(path):
    def append(row):
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(dumps(row) + "\n")
    return append


def replay(rows):
    """Replay decisions without issuing commands or relying on the replay clock."""
    gate = None
    for index, row in enumerate(rows, 1):
        message = row["message"]
        kind = message["type"]
        if gate is None:
            gate = FeedbackGate(message["task_name"], timeout=1, clock=lambda: 0)
        if gate.complete or gate.halted:
            raise ValueError("Unexpected record after stop")
        if kind == "dispatch":
            gate._dispatch(message)
            decision = "sent"
        elif kind == "plan_end":
            if header(message) != gate.session:
                raise ValueError("Unexpected episode end")
            gate.finish_plan()
            decision = "complete"
        elif kind == "interrupted":
            if not gate.current or header(message) != header(gate.current) or message["status"] != "unknown":
                raise ValueError("Unexpected interruption")
            decision = gate.interrupt(message["reason"])
        else:
            decision = gate.receive(message)
        if decision != row["decision"]:
            raise ValueError("Decision mismatch on line {}".format(index))
    if not gate or not (gate.complete or gate.halted):
        raise ValueError("Incomplete trace, no verified stop")
    return dict(records=index, advanced=gate.advanced, halted=gate.halted,
                plan_complete=gate.complete, last=gate.last)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Replay one T2 scheduler journal")
    parser.add_argument("jsonl")
    with open(parser.parse_args().jsonl, encoding="utf-8") as stream:
        report = replay(json.loads(line) for line in stream)
        last = report.pop("last")
        print(dumps(dict(report, last_command=last["command_id"],
                         outcome=last.get("reason") or summary(last))))
