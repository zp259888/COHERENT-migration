"""Real direct adapter and post-run audit, with T1's stepped CPU plant."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = REPO / "OmniGibson/Benchmark"
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT/"tests")]
from test_t1_execution import Harness, pick, move
from execution_runtime import ExecutionRunner, ExecutionPolicy
from feedback_protocol import FeedbackGate, journal, ready
from t1_adapter import run_batch, SkillFailure


class DirectFeedbackTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.trace = self.out / "feedback-t2.jsonl"
        self.gate = FeedbackGate("Merom_1_int_Task1", journal(self.trace))
        self.gate.receive(ready(self.gate.task))
        self.h = Harness()
        self.runner = ExecutionRunner(self.h, self.h.agent.step, ExecutionPolicy())
        (self.out/"manifest.json").write_text('{"mode":"all"}')

    def run_one(self, action, index):
        def emit(kind, **values):
            if kind == "skill_end":
                journal(self.out/"events.jsonl")(dict(event=kind, **values))
        run_batch(self.runner, action, self.h.agents_dict, emit, index, 1, self.gate)

    def finalize(self, status, **values):
        path = self.out/"result.json"
        path.write_text(json.dumps(dict(status=status, exit_code=0, **values)))
        proc = subprocess.run([sys.executable, "-B", str(HERE/"finalize.py"),
                               "--output", str(self.out), "--exit-code", "0"],
                              env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True)
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(proc.returncode, report["exit_code"], proc.stderr)
        return report

    def test_two_successes_and_truncated_trace(self):
        self.run_one(move(), 1)
        self.run_one(move(target=[.3, 0., 0.]), 2)
        self.gate.finish_plan()
        report = self.finalize("goal_verified")
        self.assertTrue(report["t2_feedback"]["verified"])
        self.assertEqual(report["t2_feedback"]["advanced"], 2)
        self.trace.write_bytes(b"\n".join(self.trace.read_bytes().splitlines()[:-1]))
        self.assertEqual(self.finalize("goal_verified")["status"], "feedback_unverified")

    def test_budget_trace_and_contradictory_failure(self):
        self.runner.policy.skill_steps = 1
        with self.assertRaises(SkillFailure) as error:
            self.run_one(pick(), 1)
        kwargs = dict(failure_result=error.exception.result)
        report = self.finalize("budget_verified", **kwargs)
        self.assertTrue(report["t2_feedback"]["halted"])
        self.assertEqual(report["t2_feedback"]["advanced"], 0)
        error.exception.result["info"]["limit_source"] = "global_task_budget"
        self.assertEqual(self.finalize("budget_verified", **kwargs)["status"], "feedback_unverified")
