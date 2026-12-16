"""Optional Humble integration check. Uses built messages, DDS, TCP and a CPU plant."""
import json
import os
from pathlib import Path
import socket
import sys
import time
import uuid

import rclpy
from rclpy.executors import SingleThreadedExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["COHERENT_PATH"] = str(ROOT.parents[1])

from hademo_nodes.action_publisher import ActionPublishandResultSubscribe
from hademo_nodes.sim_bridge import SimulationBridge
from test_t1_execution import Harness, move, pick
from execution_runtime import ExecutionRunner
from feedback_protocol import replay
from ros2_transport import SocketActionTransport


def main():
    run = "t2_" + uuid.uuid4().hex
    # Private namespace prevents test actions from reaching a live application.
    rclpy.init(args=["--ros-args", "-r", "__ns:=/" + run])
    trace = Path(run + ".jsonl").resolve()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(10)
    os.environ.update(COHERENT_BRIDGE_HOST="127.0.0.1",
                      COHERENT_BRIDGE_PORT=str(listener.getsockname()[1]),
                      COHERENT_FEEDBACK_LOG=str(trace))
    executor = SingleThreadedExecutor()
    scheduler = ActionPublishandResultSubscribe("Merom_1_int_Task1")
    bridge = SimulationBridge()
    executor.add_node(bridge)
    executor.add_node(scheduler)
    transport = None
    try:
        h = Harness()
        h.agent.contact = False
        runner = ExecutionRunner(h, h.agent.step)
        runner.progress_steps = 5
        scheduler.TextPlanList = ["test"]
        scheduler.translator.translate = lambda _: [
            {name: step.get(name, []) for name in scheduler.task.agent_name_list}
            for step in (move(), pick(), move(target=[.3, 0., 0.]))]
        transport = SocketActionTransport(scheduler.task_name, listener)
        deadline = time.monotonic() + 30
        executed = 0
        while not scheduler.gate.halted:
            if time.monotonic() > deadline or scheduler.gate.complete:
                raise RuntimeError("No verified failure before deadline")
            executor.spin_once(timeout_sec=.02)
            if transport.next_command:
                executed += 1
                if executed > 2:
                    raise RuntimeError("Dependent command was dispatched")
                transport.execute(runner, transport.next_command, lambda: None)
        with trace.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        report = replay(rows)
        failure = report["last"].get("results", {}).get("franka_0", {})
        if (executed != 2 or report["advanced"] != 1 or
                failure.get("reason") != "empty_grasp_or_missing_contact" or
                not any(r["decision"] == "observe" for r in rows) or
                h.agent.attach_count or len(scheduler.sim_action_list) != 2):
            raise RuntimeError("Unexpected ROS feedback: " + str(report))
        print("PASS: ROS 2/DDS + TCP; second skill failed, third blocked. Journal:", trace)
    finally:
        rclpy.shutdown()
        if transport:
            transport.close()
        listener.close()
        scheduler.destroy_node()
        bridge.destroy_node()


if __name__ == "__main__":
    main()
