"""Exercise production node callbacks over IPv4 TCP. Only ROS types/DDS are doubled."""
import argparse
from collections import deque
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ros2_hademo_ws/src"
sys.path[:0] = [str(ROOT), str(SRC / "hademo_nodes")]
from execution_runtime import ExecutionPolicy, ExecutionRunner
from feedback_protocol import describe, feedback_item, plain, replay, summary
from ros2_transport import SocketActionTransport
from test_t1_execution import Harness, move, pick

TASK = "Merom_1_int_Task1"


def message_types():
    # Generate slotted objects from the actual .msg files. A missing/renamed field
    # must fail here, even when the ROS Python generator is unavailable.
    types = dict(string=str, bool=bool, int32=int, uint64=int,
                 Float64MultiArray=lambda: NS(data=[]))

    def make(name, fields):
        def init(self):
            for key, typ in fields.items():
                setattr(self, key, types[typ]())
        return type(name, (), {"__slots__": tuple(fields), "__init__": init})

    for path in (SRC / "hademo/msg").glob("*.msg"):
        fields = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.split("#")[0].strip():
                typ, name = line.split("#")[0].split()
                fields[name] = typ.split("/")[-1]
        types[path.stem] = make(path.stem, fields)
    return NS(**types)


class Node:
    def __init__(self, name):
        self.sent = deque()
        self.logs = []

    def get_logger(self):
        return NS(info=self.logs.append, warning=self.logs.append, error=self.logs.append)

    def create_publisher(self, *args):
        return NS(publish=self.sent.append)

    def create_subscription(self, *args):
        return args[2]

    def create_timer(self, interval, callback):
        return callback


def nodes():
    messages = message_types()
    qos = NS(DurabilityPolicy=NS(TRANSIENT_LOCAL=1), HistoryPolicy=NS(KEEP_LAST=1),
             ReliabilityPolicy=NS(RELIABLE=1), QoSProfile=NS)
    with patch.dict(sys.modules, {"rclpy": NS(ok=lambda: False),
                    "rclpy.node": NS(Node=Node), "rclpy.qos": qos,
                    "rclpy.executors": NS(ExternalShutdownException=RuntimeError),
                    "std_msgs.msg": messages, "hademo.msg": messages}), \
            patch.dict(os.environ, COHERENT_PATH=str(ROOT.parents[1])):
        from hademo_nodes import sim_bridge, action_publisher
        return sim_bridge, action_publisher


bridge, publisher = nodes()


def wait_for(condition):
    deadline = time.monotonic() + 5
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("Loopback did not deliver")
        time.sleep(.001)


class Link:
    """Deliver messages one at a time, permitting reordering, omissions and duplicates."""
    def __init__(self, trace, batches):
        with patch.dict(os.environ, COHERENT_FEEDBACK_LOG=str(trace)):
            self.scheduler = publisher.ActionPublishandResultSubscribe(TASK)
        if batches is not None:
            self.scheduler.TextPlanList = [1]
            self.scheduler.translator = NS(translate=lambda _: [
                {name: batch.get(name, []) for name in self.scheduler.task.agent_name_list}
                for batch in batches])
        self.bridge = bridge.SimulationBridge()
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.client = socket.create_connection(self.listener.getsockname(), timeout=5)
        self.bridge._socket = self.client
        self.transport = SocketActionTransport(TASK, self.listener)
        self.reader = self.client.makefile("r", encoding="utf-8")
        self.commits = 0
        self.raw = []

    def read(self):
        message = json.loads(self.reader.readline())
        self.raw.append(message)
        self.bridge._on_frame(message)
        ros = self.bridge.sent.popleft()
        if message != bridge.result_to_dict(ros):
            raise AssertionError("Bridge changed structured data")
        self.scheduler.callback(ros)
        return ros

    def forward(self):
        action = self.scheduler.sent.popleft()
        self.bridge._on_action(action)
        wait_for(lambda: self.transport.next_command)
        return self.transport.next_command

    def execute(self, runner):
        command = self.forward()

        def commit():
            self.commits += 1

        # Drain TCP while the runner is writing, including large evidence.
        errors = []

        def simulate():
            try:
                self.transport.execute(runner, command, commit)
            except Exception as exc:
                errors.append(exc)
                self.transport.close()

        worker = threading.Thread(target=simulate, daemon=True)
        worker.start()
        try:
            while True:
                ros = self.read()
                if ros.message_kind == "result":
                    return ros
        finally:
            worker.join(5)
            if errors:
                raise errors[0]
            if worker.is_alive():
                raise TimeoutError("Execution did not terminate")

    def close(self):
        self.reader.close()
        self.client.close()
        self.transport.close()


@contextmanager
def connect(trace, batches):
    link = Link(trace, batches)
    try:
        yield link
    finally:
        link.close()


class Recorded:
    """Re-envelope only observed T1 terminals. No invented intermediate samples."""
    def __init__(self, rows):
        self.steps = deque(row for row in rows if row["event"] == "skill_begin")
        self.ends = deque(row for row in rows if row["event"] == "skill_end")

    def run(self, actions, context, emit, disconnected):
        begin, end = self.steps.popleft(), self.ends.popleft()
        name = end["agent"]
        spec = describe(actions)[name]
        if (begin["action"] != int(context["subtask_id"]) or
                any(begin[k] != end[k] for k in ("agent", "action", "command", "skill")) or
                spec["skill"] != end["skill"] or not end["done"] or
                end["success"] != (end["info"]["status"] == "succeeded")):
            raise ValueError("Recorded skill does not match dispatched action")
        args = plain(actions[name][1])
        if args.keys() != begin["arguments"].keys():
            raise ValueError("Argument keys differ for " + spec["skill"])
        for key, value in args.items():
            if key in ("waypoint_pos", "waypoint_ori"):
                np.testing.assert_allclose(value, begin["arguments"][key], atol=1e-7, rtol=0)
            elif value != begin["arguments"][key]:
                raise ValueError("Changed argument: " + key)
        return {name: feedback_item(name, spec, end["info"], "terminal")}


def archive(trace, path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    runner = Recorded(rows)
    states = {row["index"]: row["before"] for row in rows if row["event"] == "action_end"}
    base = publisher.worldmodel.get_state(TASK)
    with connect(trace, None) as link:
        node = link.scheduler

        def at_dispatch(task):
            return dict(base, **states.get(node.text_action_cnt, {}))

        # Archived runs predate the explicit goal command. Only compare old
        # terminal messages, without inventing any new physical observations.
        translate = node.translator.translate
        def legacy_plan(action):
            batches = translate(action)
            # v19/v20 bound before returning the arm, unlike live T3 v2.1.
            if action[1] == 'putintobasket' and action[0] == 'aliengo_0':
                batches[-2], batches[-1] = batches[-1], batches[-2]
            return [batch for batch in batches if not any(
                cmd and cmd[0] == "franka_verify_apple_goal" for cmd in batch.values())]
        with patch.object(publisher.worldmodel, "get_state", at_dispatch), patch.object(
                node.translator, "translate", legacy_plan):
            link.read()
            while node.sent:
                link.execute(runner)
        if runner.ends or runner.steps:
            raise AssertionError("Did not consume all recorded commands")
        if node.gate.halted and len(node.sim_action_list) < 2:
            raise AssertionError("No dependent command queued at failure")
        return dict(source=path.parent.name, mode="archived_terminals",
                    remaining_in_subtask=len(node.sim_action_list), tcp_frames=len(link.raw))


def stepped(trace, case):
    h = Harness()
    h.agent.contact = case != "empty"
    runner = ExecutionRunner(h, h.agent.step, ExecutionPolicy(
        skill_steps=2 if case == "budget" else 200, task_steps=500))
    runner.progress_steps = 4
    with connect(trace, [pick(), move(target=[.3, 0., 0.])]) as link:
        first = link.read()
        node = link.scheduler
        node.callback(first)
        result = link.execute(runner)
        if node.sent:
            node.callback(result)  # late success for the previous command
            link.execute(runner)
        if node.sent or link.commits != (2 if case == "valid" else 1):
            raise AssertionError("Unexpected successor")
        if node.gate.complete != (case == "valid") or h.agent.attach_count != int(case == "valid"):
            raise AssertionError("Incorrect completion or attachment")
        return dict(mode="stepped_cpu", steps=runner.task_steps,
                    tcp_frames=len(link.raw), attachments=h.agent.attach_count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for case in ["valid", "empty", "budget"] + args.archive:
        name = case.parent.name if isinstance(case, Path) else case
        trace = args.output / (name + ".jsonl")
        with redirect_stdout(io.StringIO()):
            report = archive(trace, case) if isinstance(case, Path) else stepped(trace, case)
        with trace.open(encoding="utf-8") as stream:
            check = replay(json.loads(line) for line in stream)
        last = check.pop("last")
        reports[name] = dict(report, outcome=summary(last), **check)
    result = json.dumps(reports, ensure_ascii=False, indent=2)
    print(result)
    (args.output / "summary.json").write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
