"""Python 3.7-compatible transport between OmniGibson and the ROS 2 bridge."""

import json
import os
import socket
import threading

import numpy as np

from feedback_protocol import dumps, frame, header, ready, valid_header


class SocketActionTransport:
    """Carry one T2 episode for sim.py.

    Isaac Sim 2022.2.0 embeds Python 3.7, while ROS 2 Humble's rclpy extension
    targets Python 3.10.  A loopback TCP connection keeps those ABIs in
    separate processes.  Messages are newline-delimited JSON objects.
    """

    def __init__(self, task_name, listener=None):
        self.task_name = task_name
        self._ready = ready(task_name)
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._seen = set()
        self._pending = None
        self._server = listener
        if listener is None:
            host = os.getenv("COHERENT_BRIDGE_HOST", "127.0.0.1")
            port = int(os.getenv("COHERENT_BRIDGE_PORT", "8765"))
            self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._server.bind((host, port))
            self._server.listen(1)
        print("Simulation waits for ROS 2 at", self._server.getsockname())
        self._connection, _ = self._server.accept()
        self._server.close()  # one episode per connection
        self._send(self._ready)
        self._reader_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._reader_thread.start()

    @property
    def next_command(self):
        with self._lock:
            return self._pending

    def disconnected(self):
        return self._closed.is_set()

    def _accept_action(self, message):
        if (message.get("type") != "action" or not valid_header(message)
                or message["episode_id"] != self._ready["episode_id"]
                or message["task_name"] != self.task_name):
            return
        with self._lock:
            if self._pending or message["command_id"] in self._seen:
                return
            actions = message["action"]
            if not any(actions.values()):
                raise ValueError("Empty action")
            for command in actions.values():
                if not command:
                    continue
                arguments = command[1]
                for key, width in (("waypoint_pos", 3), ("waypoint_ori", 4)):
                    if key in arguments:
                        arguments[key] = np.asarray(arguments[key], dtype=np.float64).reshape(-1, width)
            self._pending = message
            self._seen.add(message["command_id"])

    def _receive_loop(self):
        try:
            with self._connection.makefile("r", encoding="utf-8") as reader:
                for line in reader:
                    self._accept_action(json.loads(line))
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            print("ROS 2 bridge connection stopped:", error)
        finally:
            self._closed.set()
            self._connection.close()

    def _send(self, message):
        try:
            self._connection.sendall((dumps(message) + "\n").encode("utf-8"))
        except OSError:
            self._closed.set()
            raise

    def execute(self, runner, command, before_result):
        """Only the simulation thread writes. Commit world state before queue release."""
        context = header(command)
        results = runner.run(command["action"], context, self._send, self.disconnected)
        if self.disconnected():
            return
        before_result()
        with self._lock:
            if self._pending is not command:
                raise RuntimeError("No matching action in flight")
            self._pending = None
            self._send(frame(context, "result", results))

    def close(self):
        self._closed.set()
        try:
            self._connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._connection.close()
        self._reader_thread.join(timeout=2)
