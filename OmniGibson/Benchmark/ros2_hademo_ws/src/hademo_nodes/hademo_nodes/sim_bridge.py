import json
import os
import socket
import sys
import threading
import time

import rclpy
from hademo.msg import Action, Result
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy


sys.path.append(os.path.join(os.environ["COHERENT_PATH"], "OmniGibson", "Benchmark"))
from feedback_protocol import HEADER, dumps, header, valid_header


AGENT_FIELDS = (
    "franka_0",
    "franka_1",
    "franka_2",
    "aliengo_0",
    "aliengo_1",
    "aliengo_2",
    "quadrotor_0",
    "quadrotor_1",
    "quadrotor_2",
)


def action_to_dict(message):
    action = {}
    for agent_name in AGENT_FIELDS:
        command = getattr(message, agent_name)
        decoded = []
        if command.has_func:
            decoded.append(command.func_name)
            if command.args.has_args:
                arguments = {"agent_name": agent_name}
                if "attached_prim" in command.func_name or "door_open" in command.func_name:
                    arguments["attached_prim_path"] = command.args.attached_prim_path
                else:
                    arguments.update(
                        waypoint_pos=list(command.args.waypoint_pos.data),
                        waypoint_ori=list(command.args.waypoint_ori.data),
                        waypoint_ind=command.args.waypoint_ind,
                    )
                    if command.func_name.endswith("_place"):
                        arguments["support_path"] = command.args.attached_prim_path
                    elif "pick" in command.func_name:
                        arguments["attached_prim_path"] = command.args.attached_prim_path
            else:
                arguments = {"agent_name": agent_name}
            decoded.append(arguments)
        action[agent_name] = decoded
    return action


SCALARS = ("has_result", "success", "agent_or_group", "skill", "event", "status",
           "phase", "reason", "sim_step", "steps_used", "budget_remaining")
JSON_FIELDS = ("target", "completed_progress", "evidence", "info")


def ros_header(msg):
    return {key: getattr(msg, key) for key in HEADER}


def result_from_dict(message):
    result = Result()
    result.message_kind = message["type"]
    for key in HEADER:
        setattr(result, key, message[key])
    for name, item in message.get("results", {}).items():
        if name not in AGENT_FIELDS:
            raise ValueError("Unexpected agent: " + name)
        field = getattr(result, name)
        for key in SCALARS:
            setattr(field, key, item[key])
        for key in JSON_FIELDS:
            setattr(field, key, dumps(item[key]))
    return result


def result_to_dict(result):
    message = dict(ros_header(result), type=result.message_kind)
    if result.message_kind in ("ready", "disconnected"):
        return message
    message["results"] = {}
    for name in AGENT_FIELDS:
        field = getattr(result, name)
        if not (field.status or field.has_result or field.info or field.success):
            continue
        item = {key: getattr(field, key) for key in SCALARS}
        item.update({key: json.loads(getattr(field, key)) for key in JSON_FIELDS})
        message["results"][name] = item
    return message


class SimulationBridge(Node):
    def __init__(self):
        super().__init__("coherent_sim_bridge")
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._result_publisher = self.create_publisher(Result, "resultTopic", qos)
        self._action_subscription = self.create_subscription(Action, "actionTopic", self._on_action, qos)
        self._socket = None
        self._send_lock = threading.Lock()
        self._session = self._pending = None
        self._seen = set()
        threading.Thread(target=self._connection_loop, daemon=True).start()

    def _connection_loop(self):
        host = os.getenv("COHERENT_BRIDGE_HOST", "127.0.0.1")
        port = int(os.getenv("COHERENT_BRIDGE_PORT", "8765"))
        attempts = 0
        while rclpy.ok():
            try:
                with socket.create_connection((host, port), timeout=2.0) as connection:
                    connection.settimeout(None)
                    with self._send_lock:
                        self._socket = connection
                    with connection.makefile("r", encoding="utf-8") as reader:
                        for line in reader:
                            self._on_frame(json.loads(line))
            except (OSError, ValueError, TypeError, KeyError, AssertionError) as error:
                attempts += 1
                if rclpy.ok() and (attempts == 1 or attempts % 10 == 0):
                    self.get_logger().warning("Bridge connection: %s" % error)
            finally:
                with self._send_lock:
                    pending = self._pending
                    self._socket = self._session = self._pending = None
                if pending and rclpy.ok():
                    self._result_publisher.publish(result_from_dict(dict(pending, type="disconnected")))
            if rclpy.ok():
                time.sleep(1.0)

    def _on_frame(self, message):
        kind = message["type"]
        with self._send_lock:
            if kind == "ready":
                if self._session or not valid_header(message, False):
                    return
                self._session = header(message)
            elif (kind not in ("progress", "member_end", "result") or
                  not self._pending or header(message) != self._pending):
                return
            result = result_from_dict(message)
            if kind == "result":
                self._pending = None
        self._result_publisher.publish(result)

    def _on_action(self, message):
        context = ros_header(message)
        with self._send_lock:
            if (not self._session or self._pending or not valid_header(context)
                    or context["episode_id"] != self._session["episode_id"]
                    or context["task_name"] != self._session["task_name"]
                    or context["command_id"] in self._seen):
                return
            self._pending = context
            self._seen.add(context["command_id"])
            try:
                payload = dumps(dict(context, type="action", action=action_to_dict(message)))
                self._socket.sendall((payload + "\n").encode("utf-8"))
            except (OSError, ValueError) as error:
                self.get_logger().error("Failed to forward action: %s" % error)
                self._pending = None
                self._result_publisher.publish(result_from_dict(dict(context, type="disconnected")))


def main(args=None):
    rclpy.init(args=args)
    node = SimulationBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
