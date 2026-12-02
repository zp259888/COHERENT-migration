"""Offline regression tests. Fake only the API boundary, run real PEFA code."""

import contextlib
import copy
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PEFA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PEFA))
sys.path.insert(0, str(PEFA.parent))

# Permit offline testing on a machine without the provider SDK installed.
# If installed, use the real SDK imports; all clients below are still mocked.
if importlib.util.find_spec('openai') is None:
    sdk = types.ModuleType('openai')
    sdk.OpenAIError = type('OpenAIError', (Exception,), {})
    sdk.OpenAI = sdk.DefaultHttpxClient = lambda **kw: None
    sys.modules['openai'] = sdk
if importlib.util.find_spec('backoff') is None:
    backoff = types.ModuleType('backoff')
    backoff.expo = None
    backoff.on_exception = lambda *a, **kw: (lambda fn: fn)
    sys.modules['backoff'] = backoff

import LLM
import LLM_oracle
import main
import planner_protocol
from args import get_args
from experiment_record import Recorder, goal_progress, validate_action_effect
from planner_protocol import capability, parse_action, parse_oracle, ProtocolParseError
from planner_protocol import parse_capability
from planner_feedback import assess_decline, validate_references

ACTIONS = ['[open] <microwave>(15)', '[grab] <bread>(26)',
           '[putinto] <bread>(26) into <plate>(51)', '[grab] <milkbox>(30)',
           '[putinto] <milkbox>(30) into <microwave>(15)']


def scripted_answers(prefix='**YES I CAN.** I can perform this action.', blanks=0):
    answers = []
    for _ in range(blanks):
        instruction = f'Hello <robot arm>(24): Please {ACTIONS[0]}.'
        answers.extend([instruction, instruction, 'Unrecognized status prefix.'])
    for action in ACTIONS:
        instruction = f'Hello <robot arm>(24): Please {action}.'
        answers.extend([instruction, instruction, prefix, f'```text\n{action}\n```',
                        'The chosen action satisfies the instruction.'])
    return answers


class FakeClient:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []
        self.chat = types.SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        answer = next(self.answers)
        if isinstance(answer, BaseException):
            raise answer
        finish = 'stop'
        details = None
        if isinstance(answer, dict):
            finish = answer.get('finish', 'stop')
            details = answer.get('usage')
            answer = answer.get('text', '')
        usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5,
                                      model_dump=lambda: details or {'prompt_tokens': 10, 'completion_tokens': 5})
        return types.SimpleNamespace(id=f'offline-{len(self.calls)}', model='offline-test-model', usage=usage,
                                     choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=answer),
                                                                    finish_reason=finish)])


class ProtocolTests(unittest.TestCase):
    def test_markdown_capability_and_short_decline(self):
        for text in ('YES I CAN.', '**YES I CAN.**', '```text\nYES I CAN.\n```', '\n> YES I CAN.'):
            self.assertEqual(capability(text), 'yes')
        self.assertEqual(capability('**SORRY I CANNOT.**'), 'no')

    def test_single_option_and_canonical_actions(self):
        candidates = ACTIONS[:2]
        for text in ('A', '**A.**', '(A)', 'Option A', 'Answer: A', '`[open] <microwave> (15)`'):
            self.assertEqual(parse_action(candidates, text)['action'], candidates[0])
        self.assertEqual(parse_action(['<robot dog>(23): [land_on] <table>(2)'],
                                      '<robot_dog> (23): [land on] <table> (2)')['status'], 'accepted')

    def test_never_guess_invalid_ambiguous_or_conflicting_actions(self):
        for text in ('Z', '[grab] <bread>(999)', 'A. [grab] <bread>(26)',
                     '\n'.join(ACTIONS[:2]), '[open] <microwave>(15) then [dance] <bread>(26)', '', None):
            self.assertIsNone(parse_action(ACTIONS[:2], text)['action'], text)
        self.assertEqual(parse_action([], 'A')['reason'], 'no_available_actions')

    def test_oracle_robot_validation(self):
        ids = {0: ['robot arm', 24], 1: ['robot dog', 23]}
        self.assertEqual(parse_oracle('**Hello <robot_arm>(24): open the microwave.**', ids)['agent_index'], 0)
        for text in ('Hello <robot dog>(24): grab.', 'Hello <robot arm>(99): grab.',
                     'Hello <robot arm>(24):', 'no instruction',
                     'Hello <robot arm>(24): grab. Hello <robot dog>(23): move.'):
            self.assertEqual(parse_oracle(text, ids)['status'], 'rejected')


class PlannerHarness(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def arguments(self, repeat=1, task=2, extra_args=None):
        return get_args(['--env', 'env0', '--task', str(task), '--repeat', str(repeat), '--source', 'openai',
                         '--api_key', 'offline-test-secret', '--lm_id', 'offline-model',
                         '--log_dir', self.temp.name, '--top_p', '0.9'] + (extra_args or []))

    def run_fake(self, answers, repeat=1, task=2, extra_args=None):
        client = FakeClient(answers)
        with patch.object(LLM, 'create_client', return_value=client), \
             patch.object(LLM_oracle, 'create_client', return_value=client), \
             contextlib.redirect_stdout(io.StringIO()):
            directory, results = main.run_experiment(self.arguments(repeat, task, extra_args))
        return directory, results, client

    def events(self, directory, result):
        return [json.loads(line) for line in (directory / result['attempt_id'] / 'events.jsonl').read_text(encoding='utf-8').splitlines()]


class IntegrationTests(PlannerHarness):
    def test_markdown_five_action_task_and_independent_repeats(self):
        directory, results, client = self.run_fake(scripted_answers() * 2, repeat=2)
        self.assertEqual([(r['success'], r['rounds'], r['executed_actions']) for r in results],
                         [(True, 5, 5), (True, 5, 5)])
        self.assertEqual(len(client.calls), 50)
        self.assertTrue(all(c['top_p'] == 0.9 for c in client.calls))
        for result in results:
            self.assertEqual(result['api']['requests'], 25)
            events = self.events(directory, result)
            rounds = [e for e in events if e['event'] == 'round_result']
            self.assertTrue(all(e['subtask_validation']['status'] == 'passed' for e in rounds))
            self.assertTrue(all(not e['physical_execution_observed'] for e in rounds))
            trajectory = json.loads((directory / result['attempt_id'] / 'trajectory.json').read_text(encoding='utf-8'))
            self.assertNotEqual(trajectory[0]['env_graph'], trajectory[-1]['env_graph'])
            self.assertFalse(any(e['from_id'] == 24 and e['to_id'] == 26 and e['relation_type'] == 'HOLD'
                                 for e in trajectory[0]['env_graph']['edges']))
        metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        self.assertIn('code_sha256', metadata)
        self.assertIsNone(metadata['billing_cost'])
        self.assertIn('oracle', metadata['prompts'])
        for p in directory.rglob('*'):
            if p.is_file() and p.suffix in ('.json', '.jsonl', '.txt'):
                self.assertNotIn('offline-test-secret', p.read_text(encoding='utf-8'), str(p))

    def test_seven_rounds_are_not_seven_executed_actions(self):
        directory, results, _ = self.run_fake(scripted_answers(blanks=2))
        result = results[0]
        self.assertTrue(result['success'])
        self.assertEqual((result['rounds'], result['executed_actions'], result['no_action_rounds']), (7, 5, 2))
        self.assertEqual(result['failure_counts'], {'output_format_error': 2})
        rounds = [e for e in self.events(directory, result) if e['event'] == 'round_result']
        self.assertEqual(rounds[0]['execution']['status'], 'not_attempted')

    def test_bad_oracle_does_not_crash_or_leave_agent_id_unbound(self):
        directory, results, _ = self.run_fake(['bad instruction', 'bad instruction'] * 11)
        result = results[0]
        self.assertEqual((result['success'], result['rounds'], result['executed_actions']), (False, 11, 0))
        self.assertEqual(result['termination_reason'], 'round_budget_exceeded')
        rounds = [e for e in self.events(directory, result) if e['event'] == 'round_result']
        self.assertTrue(all(e['agent_id'] is None for e in rounds))

    def test_legacy_budget_boundary_stays_comparable(self):
        directory, results, _ = self.run_fake(scripted_answers(blanks=6))
        self.assertEqual((results[0]['success'], results[0]['rounds']), (False, 11))
        self.assertEqual(results[0]['termination_reason'], 'round_budget_exceeded')
        rounds = [e for e in self.events(directory, results[0]) if e['event'] == 'round_result']
        self.assertTrue(rounds[-1]['task_complete'])

    def test_decline_without_explanation_does_not_index_past_string(self):
        instruction = 'Hello <robot arm>(24): Please open the microwave.'
        directory, results, _ = self.run_fake([instruction, instruction, 'SORRY I CANNOT.'] * 11)
        self.assertEqual(results[0]['executed_actions'], 0)
        self.assertEqual(results[0]['failure_counts'], {'agent_declined': 11})

    def test_parser_bug_is_not_model_or_oracle_failure(self):
        with patch.object(planner_protocol, 'parse_action', side_effect=ValueError('parser defect')):
            _, results, _ = self.run_fake(scripted_answers())
        self.assertEqual(results[0]['failure_counts'], {'parse_error': 1})
        self.assertEqual(results[0]['executed_actions'], 0)

    def test_execution_exception_is_separate_and_stops_partial_state(self):
        with patch.object(main.Get_env_info, 'step', side_effect=RuntimeError('transition failed')):
            directory, results, _ = self.run_fake(scripted_answers())
        self.assertEqual(results[0]['failure_counts'], {'execution_error': 1})
        self.assertEqual(results[0]['executed_actions'], 1)
        self.assertEqual(results[0]['completed_transitions'], 0)

    def test_returned_transition_can_fail_action_acceptance(self):
        def noop(env, *args):
            return False, [], [], env.task_goal, env.steps + 1
        with patch.object(main.Get_env_info, 'step', noop):
            directory, results, _ = self.run_fake(scripted_answers())
        # The first open was dispatched and returned, but did not change CLOSED to OPEN.
        rounds = [e for e in self.events(directory, results[0]) if e['event'] == 'round_result']
        self.assertEqual(rounds[0]['failure_category'], 'subtask_validation_failed')
        self.assertEqual(rounds[0]['execution']['status'], 'returned')
        self.assertEqual(rounds[0]['subtask_validation']['instruction_acceptance'], 'not_evaluated')

    def test_api_failure_is_recorded_and_next_attempt_still_runs(self):
        # A non-retryable provider error terminates attempt 1; attempt 2 is independent.
        class AuthError(LLM_oracle.OpenAIError):
            status_code = 401
        _, results, _ = self.run_fake([AuthError('bad credential')] + scripted_answers(), repeat=2)
        self.assertEqual(results[0]['termination_reason'], 'api_error')
        self.assertEqual(results[0]['api']['errors'], 1)
        self.assertTrue(results[1]['success'])

    def test_redaction_and_unique_run_directories(self):
        recorder = Recorder(Path(self.temp.name) / 'redaction', 'secret-value')
        recorder.event('test', api_key='secret-value', error='echo secret-value',
                       nested={'Authorization': 'Bearer secret-value'})
        text = (recorder.directory / 'events.jsonl').read_text()
        self.assertNotIn('secret-value', text)
        self.assertNotIn('api_key', text)
        first, _, _ = self.run_fake(scripted_answers())
        second, _, _ = self.run_fake(scripted_answers())
        self.assertNotEqual(first, second)

    def test_config_override_and_duplicate_dataset_rejection(self):
        args = get_args(['--config', str(PEFA / 'configs/glm53_original.json'), '--task', '2', '--repeat', '1'])
        self.assertEqual((args.task, args.repeat, args.lm_id), ([2], 1, 'glm-5.3-flash'))
        data = json.loads((PEFA / 'env/env3.json').read_text(encoding='utf-8'))
        with self.assertRaisesRegex(ValueError, 'duplicate node IDs'):
            main.validate_tasks(data, [18])



