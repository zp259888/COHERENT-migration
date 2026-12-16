"""T2 acceptance: runner -> TCP -> bridge -> ROS-shaped message -> scheduler."""
from copy import deepcopy
import ast
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from t2_loopback import (TASK, ROOT, bridge, connect, publisher, wait_for, Harness, move, pick,
                         ExecutionRunner)
from ros2_transport import SocketActionTransport
from feedback_protocol import FeedbackGate, describe, dumps, frame, header, ready, replay


class LinkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.trace = Path(tmp.name)/"test.jsonl"
        self.h = Harness()
        self.runner = ExecutionRunner(self.h, self.h.agent.step)
        self.runner.progress_steps = 3

    def rows(self):
        return [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines()]

    def test_real_encoded_waypoint_and_duplicate_during_identical_next_skill(self):
        with connect(self.trace, [move(), move(target=[.3, 0., 0.])]) as link:
            node = link.scheduler
            init = link.read()
            self.assertEqual(node.sent[0].franka_0.args.waypoint_ind, 0)
            self.assertEqual(len(node.sim_action_list), 2)
            node.callback(init)
            self.assertEqual(len(node.sent), 1)
            first = link.execute(self.runner)
            self.assertGreater(self.h.agent.position[0], .12)
            self.assertEqual(node.gate.advanced, 1)
            original = node.sent[0]
            node.callback(first)
            node.callback(init)
            for key in ("command_id", "episode_id", "subtask_id", "schema_version", "task_name"):
                stale = deepcopy(first)
                stale.command_id = original.command_id
                setattr(stale, key, "wrong")
                node.callback(stale)
            self.assertEqual(len(node.sent), 1)
            self.assertEqual(len(node.sim_action_list), 1)
            self.assertFalse(node.gate.halted)
            final = link.execute(self.runner)
            node.callback(final)
            self.assertGreater(self.h.agent.position[0], .27)
            self.assertFalse(node.sent)
            self.assertTrue(node.gate.complete)
            self.assertEqual(replay(self.rows())["advanced"], 2)
            self.assertEqual(first.subtask_id, final.subtask_id)
            self.assertNotEqual(first.command_id, final.command_id)
            self.assertEqual(len(publisher.Merom_1_int_Task1_TextPlanList), 10)

    def test_socket_and_bridge_keep_empty_grasp_evidence_and_halt(self):
        self.h.agent.contact = False
        with connect(self.trace, [pick(), move()]) as link:
            link.read()
            result = link.execute(self.runner)
            self.assertTrue(result.franka_0.has_result)
            self.assertFalse(result.franka_0.success)
            self.assertEqual(link.scheduler.gate.last, link.raw[-1])
            raw = json.loads(result.franka_0.info)
            self.assertEqual(raw["reason"], "empty_grasp_or_missing_contact")
            self.assertFalse(raw["grasp_evidence"]["both_fingers_contact"])
            self.assertEqual(raw["contact_verification_frames"], 10)
            self.assertEqual(len(link.scheduler.sim_action_list), 2)
            self.assertFalse(link.scheduler.sent)
            check = replay(self.rows())
            self.assertTrue(check["halted"])
            self.assertEqual(check["last"]["results"]["franka_0"]["info"], raw)

    def test_failed_loading_prevents_takeoff_with_utf8_and_nested_samples(self):
        def reject(**kw):
            return True, False, dict(phase="verify_release", reason="装载偏离",
                                     offset=np.array([.073, 0.]), contacts=[{"ok": np.bool_(False)}],
                                     evidence={"image_refs": ["图像/1.png"]})
        self.h.franka_load = reject
        with connect(self.trace, [{"franka_0": ["franka_load", {}]},
                                 {"quadrotor_0": ["quadrotor_takeoff", {}]}]) as link:
            link.read()
            link.execute(self.runner)
            item = link.scheduler.gate.last["results"]["franka_0"]
            self.assertEqual(item["info"]["contacts"], [{"ok": False}])
            self.assertEqual(item["evidence"], {"image_refs": ["图像/1.png"]})
            self.assertEqual(item["reason"], "装载偏离")
            self.assertFalse(link.scheduler.sent)
            self.assertEqual(link.scheduler.gate.advanced, 0)

    def test_global_timeout_reason_not_lost(self):
        self.runner.policy.task_steps = 2
        with connect(self.trace, [move(), pick()]) as link:
            link.read()
            end = link.execute(self.runner)
            self.assertEqual(end.franka_0.status, "timeout")
            self.assertEqual(end.franka_0.steps_used, 2)
            self.assertEqual(end.franka_0.budget_remaining, 0)
            self.assertEqual(json.loads(end.franka_0.info)["limit_source"], "global_task_budget")
            self.assertFalse(link.scheduler.sent)

    def test_phases_and_periodic_progress_do_not_consume_queue(self):
        with connect(self.trace, [pick()]) as link:
            link.read()
            link.execute(self.runner)
            events = [f["results"]["franka_0"] for f in link.raw[1:]]
            self.assertEqual(events[0]["event"], "start")
            self.assertEqual(events[0]["steps_used"], 0)
            self.assertEqual(events[-1]["event"], "terminal")
            self.assertEqual(events[-1]["phase"], "verify")
            phases = [e["phase"] for e in events if e["event"] == "phase"]
            for phase in ("open", "approach", "close", "contact_check", "lift"):
                self.assertIn(phase, phases)
            periodic = [e for e in events if e["event"] == "periodic"]
            self.assertTrue(periodic)
            for item in events[:-1]:
                self.assertEqual(item["status"], "running")
                self.assertFalse(item["has_result"] or item["success"])
                self.assertEqual(item["sim_step"] + item["budget_remaining"], 20000)
            self.assertTrue(all(e["steps_used"] % 3 == 0 for e in periodic))
            self.assertEqual(link.scheduler.gate.advanced, 1)

    def test_mixed_batch_early_failure_waits_for_independent_member(self):
        self.h.agents_dict["aliengo_0"] = self.h.agent
        self.h.agents_memory_dict["aliengo_0"] = dict(self.h.agents_memory_dict["franka_0"])
        actions = dict(move(), aliengo_0=["explode", {}])
        with connect(self.trace, [actions, pick()]) as link:
            link.read()
            end = link.execute(self.runner)
            self.assertTrue(end.franka_0.success)
            self.assertFalse(end.aliengo_0.success)
            self.assertEqual([m["type"] for m in link.raw].count("member_end"), 2)
            self.assertFalse(link.scheduler.sent)
            self.assertTrue(replay(self.rows())["halted"])

    def test_transport_rejects_duplicate_and_busy_actions_even_without_bridge_filter(self):
        with connect(self.trace, [move(), move()]) as link:
            link.read()
            active = link.forward()
            duplicate = dict(header(active), type="action",
                             action={"franka_0": ["instant", {}]})
            for msg in [duplicate, dict(duplicate, command_id="busy")]:
                link.client.sendall((dumps(msg)+"\n").encode())
            # Send a sentinel after those frames and wait for ordered consumption.
            done = threading.Event()
            accept = link.transport._accept_action

            def capture(msg):
                accept(msg)
                if msg.get("command_id") == "sentinel":
                    done.set()

            link.transport._accept_action = capture
            sentinel = dict(duplicate, command_id="sentinel", episode_id="elsewhere")
            link.client.sendall((dumps(sentinel)+"\n").encode())
            self.assertTrue(done.wait(3))
            self.assertIs(link.transport.next_command, active)
            link.transport.execute(self.runner, active, lambda: None)
            while link.read().message_kind != "result":
                pass
            link.client.sendall((dumps(duplicate)+"\n").encode())
            next_cmd = link.forward()
            self.assertNotEqual(next_cmd["command_id"], duplicate["command_id"])

    def test_real_eof_not_success(self):
        with connect(self.trace, [move(), pick()]) as link:
            link.read()
            cmd = link.forward()
            link.client.shutdown(socket.SHUT_RDWR)
            wait_for(link.transport.disconnected)
            results = self.runner.run(cmd["action"], header(cmd), disconnected=link.transport.disconnected)
            self.assertEqual(results["franka_0"]["status"], "unknown")
            self.assertEqual(self.runner.task_steps, 0)
            link.scheduler.callback(bridge.result_from_dict(dict(header(cmd), type="disconnected")))
            self.assertFalse(link.scheduler.sent)
            self.assertEqual(replay(self.rows())["last"]["reason"], "transport_disconnected")

    def test_live_bridge_reader_and_sim_commit_then_unexpected_eof(self):
        # The TCP reader and bridge connection thread run without manual delivery.
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(4)
        self.addCleanup(listener.close)
        active = threading.Event()
        active.set()
        with patch.dict(os.environ, COHERENT_BRIDGE_HOST="127.0.0.1",
                        COHERENT_BRIDGE_PORT=str(listener.getsockname()[1]),
                        COHERENT_FEEDBACK_LOG=str(self.trace)), patch.object(bridge.rclpy, "ok", active.is_set):
            node = publisher.ActionPublishandResultSubscribe(TASK)
            node.TextPlanList = [1]
            node.translator.translate = lambda _: [
                {name: step.get(name, []) for name in node.task.agent_name_list}
                for step in (move(), pick(), move())]
            relay = bridge.SimulationBridge()
            transport = SocketActionTransport(TASK, listener)
            try:
                wait_for(lambda: relay.sent)
                node.callback(relay.sent.popleft())
                relay._on_action(node.sent.popleft())
                wait_for(lambda: transport.next_command)
                tree = ast.parse((ROOT/"sim.py").read_text(encoding="utf-8"))
                method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                              and n.name == "running_next_step_action")
                module = ast.parse("")
                module.body = [method]
                namespace = {}
                exec(compile(module, "sim.py", "exec"), namespace)
                order = []
                app = NS(simnode=transport, execution_runner=self.runner,
                         logger=NS(action_round_plus1=lambda: order.append("count")),
                         update_worldmodel=lambda: order.append("world"))
                namespace[method.name](app, transport.next_command)
                self.assertEqual(order, ["count", "world"])
                wait_for(lambda: relay.sent and relay.sent[-1].message_kind == "result")
                while relay.sent:
                    node.callback(relay.sent.popleft())
                self.assertEqual(node.gate.advanced, 1)
                relay._on_action(node.sent.popleft())
                wait_for(lambda: transport.next_command)
                transport.close()
                wait_for(lambda: relay.sent)
                node.callback(relay.sent.popleft())
                self.assertTrue(node.gate.halted)
                self.assertFalse(node.sent)
                self.assertEqual(replay(self.rows())["last"]["reason"], "transport_disconnected")
            finally:
                active.clear()
                transport.close()

    def test_broken_ros_json_cannot_pass_even_with_true_flags(self):
        with connect(self.trace, [move(), pick()]) as link:
            link.read()
            cmd = link.forward()
            results = self.runner.run(cmd["action"])
            msg = bridge.result_from_dict(frame(cmd, "result", results))
            msg.franka_0.info = "{"
            link.scheduler.callback(msg)
            self.assertFalse(link.scheduler.sent)
            self.assertEqual(replay(self.rows())["last"]["reason"], "invalid_terminal")


class GateTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.rows = []
        self.gate = FeedbackGate(TASK, self.rows.append, timeout=2., clock=lambda: self.now)
        self.gate.receive(ready(TASK))
        self.ctx = self.gate.dispatch(move(), 1)
        h = Harness()
        self.events = []
        self.results = ExecutionRunner(h, h.agent.step).run(move(), self.ctx, self.events.append)
        self.terminal = frame(self.ctx, "result", self.results)

    def test_progress_disabled_still_emits_start_and_phase(self):
        h = Harness()
        events = []
        with patch.dict(os.environ, COHERENT_PROGRESS_STEPS="0"):
            ExecutionRunner(h, h.agent.step).run(move(), self.ctx, events.append)
        self.assertEqual([e["results"]["franka_0"]["event"] for e in events], ["start", "phase"])

    def test_incomplete_success_cannot_release_batch(self):
        self.gate.current["expected"].update(describe(move("franka_1")))
        self.assertEqual(self.gate.receive(self.terminal), "invalid")
        self.assertTrue(self.gate.halted)

    def test_inconsistent_success_wrong_goal_or_counters_are_invalid(self):
        for change in ({"status": "failed"}, {"success": "true"}, {"has_result": False},
                       {"target": {}}, {"skill": "other"}, {"info": {}}, {"sim_step": 500}):
            gate = deepcopy(self.gate)
            msg = deepcopy(self.terminal)
            msg["results"]["franka_0"].update(change)
            self.assertEqual(gate.receive(msg), "invalid")
            self.assertFalse(gate.advanced)

    def test_wrong_identity_and_repeated_progress_do_not_feed_watchdog(self):
        self.now = 11.
        self.gate.receive(self.events[0])
        self.now = 12.5
        self.assertEqual(self.gate.receive(self.events[0]), "ignored")
        self.assertEqual(self.gate.receive(dict(self.terminal, command_id="stale")), "ignored")
        self.gate.receive(ready(TASK))
        self.now = 13.
        self.assertEqual(self.gate.check_timeout(), "halt")
        self.assertEqual(self.gate.receive(self.terminal), "ignored")
        self.assertEqual(self.gate.last["status"], "unknown")
        self.assertEqual(replay(self.rows)["last"]["reason"], "feedback_timeout")

    def test_missing_feedback_with_no_progress(self):
        self.now += 2
        self.assertEqual(self.gate.check_timeout(), "halt")
        self.assertEqual(self.gate.advanced, 0)
        self.assertTrue(replay(self.rows)["halted"])

    def test_unknown_skill_report_overrides_inconsistent_success(self):
        h = Harness()
        h.unsure = lambda **kw: (True, True, dict(status="unknown", reason="occluded"))
        result = ExecutionRunner(h, h.agent.step).run({"franka_0": ["unsure", {}]})
        self.assertFalse(result["franka_0"]["success"])
        self.assertEqual(result["franka_0"]["status"], "unknown")

    def test_relabelled_old_result_with_reset_global_clock_is_rejected(self):
        self.assertEqual(self.gate.receive(self.terminal), "advance")
        second = self.gate.dispatch(move(), 2)
        self.assertEqual(self.gate.receive(frame(second, "result", self.results)), "invalid")
        self.assertEqual(self.gate.advanced, 1)

    def test_wrong_ready_and_early_terminal_do_not_start_or_poison_replay(self):
        rows = []
        gate = FeedbackGate(TASK, rows.append)
        self.assertEqual(gate.receive(ready("other")), "ignored")
        self.assertEqual(gate.receive(self.terminal), "ignored")
        with self.assertRaises(ValueError):
            gate.dispatch(move(), 1)
        gate.receive(ready(TASK))
        ctx = gate.dispatch(move(), 1)
        gate.receive(frame(ctx, "result", self.results))
        gate.finish_plan()
        self.assertEqual(replay(rows)["advanced"], 1)

    def test_trace_truncation_and_decision_tampering_detected(self):
        self.gate.receive(self.terminal)
        self.gate.finish_plan()
        self.assertTrue(replay(self.rows)["plan_complete"])
        with self.assertRaises(ValueError):
            replay(self.rows[:-1])
        self.rows[-2]["decision"] = "halt"
        with self.assertRaises(ValueError):
            replay(self.rows)

    def test_nonfinite_diagnostics_cannot_be_serialized_as_success(self):
        h = Harness()
        for done in (False, True):
            h.invalid = lambda **kw: (done, done, {"value": np.nan})
            events = []
            result = ExecutionRunner(h, h.agent.step).run({"franka_0": ["invalid", {}]},
                                                          self.ctx, events.append)
            self.assertEqual(result["franka_0"]["status"], "unknown")
            self.assertEqual(result["franka_0"]["reason"], "invalid_feedback")
            self.assertNotIn("NaN", dumps(result))

    def test_skill_begin_exception_still_has_terminal(self):
        h = Harness()
        h.begin_command = lambda _: (_ for _ in ()).throw(ValueError("init"))
        results = ExecutionRunner(h, h.agent.step).run(move(), self.ctx, self.gate.receive)
        self.assertEqual(self.gate.receive(frame(self.ctx, "result", results)), "halt")
        self.assertEqual(results["franka_0"]["reason"], "initialization_exception")
        self.assertEqual(results["franka_0"]["info"]["cleanup_error"], "init")
