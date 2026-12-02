"""v3 回归：真实符号环境 + 模拟 API；不产生远程请求或声称 GLM 成功率。"""

import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch

from test_baseline import PlannerHarness, scripted_answers, parse_action, PEFA
from args import get_args
from model_client import create_client
from openai import OpenAIError
from replay_feedback import replay_attempt


class FeedbackV3Tests(PlannerHarness):
    def test_actual_task9_format_variants_and_prefixed_actions(self):
        # 复现用户 v2 第 1、11、16 轮的三类回答；双反斜杠是原始数据，不是推测。
        fixtures = [
            (['[takeoff_from] <livingroom floor>(5)'],
             r'**A. [takeoff_from] \\<livingroom floor\\>(5)**', 0),
            (['[puton] <plate>(51) on <dining table>(13)', '[putinto] <plate>(51) into <basket>(25)'],
             r'B. [putinto] \\<plate\\>(51) into \\<basket\\>(25)', 1),
            (['[land_on] <dining table>(13)', '[movetowards] <livingroom floor>(5)',
              '[movetowards] <childroom>(2)', '[movetowards] <kitchen>(6)'],
             'D. [movetowards] kitchen(6)', 3),
            (['[putinto] <plate>(51) into <basket>(25)'], '[putinto] plate(51) into basket(25)', 0),
            (['<robot dog>(23): [movetowards] <kitchen>(6)'],
             'A. <robot_dog>(23): [movetowards] kitchen(6)', 0)]
        for actions, text, index in fixtures:
            with self.subTest(text=text):
                parsed = parse_action(actions, text)
                self.assertEqual(parsed['action'], actions[index])
                self.assertTrue(parsed['format_recovered'])

    def test_normalization_never_repairs_semantics_or_discards_extra_instructions(self):
        actions = ['[movetowards] <kitchen>(6)', '[movetowards] <childroom>(2)']
        for text in ('A. [movetowards] bedroom(6)', 'A. [movetowards] kitchen(999)',
                     'B. [movetowards] kitchen(6)', '[movetowards] <kitchen(6)',
                     '[movetowards] kitchen>(6)', '[movetowards] kitchen(6) then stop',
                     'Do not [movetowards] kitchen(6)', '[movetowards] kitchen(6) [grab] plate(51)',
                     '[movetowards] kitchen(6) plate(51)', r'[movetowards] kit\chen(6)'):
            self.assertIsNone(parse_action(actions, text)['action'], text)

    def test_recovered_format_executes_once_and_retains_raw_answer(self):
        answers = scripted_answers()
        raw = r'**[open] \\<microwave\\>(15)**'
        answers[3] = raw
        directory, results, _ = self.run_fake(answers)
        result = results[0]
        self.assertEqual((result['success'], result['rounds'], result['format_recoveries']), (True, 5, 1))
        rounds = [e for e in self.events(directory, result) if e['event'] == 'round_result']
        self.assertEqual(rounds[0]['agent_info']['raw_outputs']['agent_selection'], raw)
        self.assertEqual(rounds[0]['action'], '[open] <microwave>(15)')
        summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['format_recoveries'], 1)

    def test_judge_generation_errors_are_warnings_and_do_not_cancel_valid_action(self):
        for response, reason in (({'text': '', 'finish': 'length'}, 'output_truncated'),
                                 ('', 'empty_output'), ({'text': 'partial', 'finish': 'length'}, 'output_truncated')):
            with self.subTest(reason=reason, response=response):
                answers = scripted_answers()
                answers[4] = response
                directory, results, client = self.run_fake(answers)
                result = results[0]
                self.assertEqual((result['success'], result['rounds'], result['executed_actions']), (True, 5, 5))
                self.assertEqual(result['failure_counts'], {})
                self.assertEqual(result['warning_counts'], {'agent_judge/' + reason: 1})
                events = self.events(directory, result)
                row = next(e for e in events if e['event'] == 'round_result')
                self.assertEqual(row['subtask_validation']['status'], 'passed')
                self.assertEqual(row['agent_info']['judge_status'], 'unavailable')
                self.assertIsNone(row['failure_root'])
                self.assertTrue(row['warnings'][0]['evidence']['call_id'])
                feedback = json.loads((directory / result['attempt_id'] / 'feedback.jsonl').read_text(encoding='utf-8').splitlines()[0])
                self.assertEqual(feedback['status'], 'executed')
                self.assertEqual(feedback['warnings'][0]['reason'], reason)
                self.assertEqual(events[feedback['evidence_ref']['line'] - 1]['decision_id'], feedback['decision_id'])
                self.assertLess(len(feedback['message']), 220)
                self.assertIn('agent_judge/' + reason, client.calls[5]['messages'][-1]['content'])
                self.assertEqual(replay_attempt(directory / result['attempt_id'])['outcomes'],
                                 {'would_dispatch_with_judge_warning': 1, 'action_accepted': 4})

    def test_judge_api_error_is_diagnostic_and_preserves_error_evidence(self):
        error = OpenAIError('offline-test-secret must be redacted')
        error.status_code = 401  # 不重试的 SDK 错误；在安装真实 backoff 的环境也不等待。
        answers = scripted_answers()
        answers[4] = error
        directory, results, client = self.run_fake(answers)
        result = results[0]
        self.assertTrue(result['success'])
        self.assertEqual(result['api']['errors'], 1)
        self.assertEqual(result['warning_counts'], {'agent_judge/OpenAIError': 1})
        self.assertEqual(result['failure_counts'], {})
        attempt = directory / result['attempt_id']
        text = (attempt / 'events.jsonl').read_text(encoding='utf-8')
        self.assertNotIn('offline-test-secret', text)
        self.assertIn('[REDACTED]', text)
        event = next(e for e in self.events(directory, result) if e['event'] == 'round_result')
        self.assertEqual(event['warnings'][0]['evidence']['status_code'], 401)
        self.assertEqual(len(client.calls), 25)

    def test_required_judge_policy_keeps_old_cancellation_behavior(self):
        answers = scripted_answers()
        directory, results, _ = self.run_fake(answers[:4] + [{'text': '', 'finish': 'length'}] + answers,
                                               extra_args=['--judge_policy', 'required'])
        result = results[0]
        self.assertEqual((result['success'], result['rounds'], result['executed_actions']), (True, 6, 5))
        self.assertEqual(result['failure_stage_counts'], {'agent_judge': 1})
        self.assertEqual(result['warning_counts'], {})
        row = next(e for e in self.events(directory, result) if e['event'] == 'round_result')
        self.assertEqual(row['graph_before'], row['graph_after'])
        self.assertIsNone(row['action'])

    def test_advisory_judge_cannot_bypass_invalid_action(self):
        answers = scripted_answers()
        bad = '[open] <microwave>(999)'
        directory, results, client = self.run_fake(answers[:3] + [bad] + answers)
        result = results[0]
        self.assertTrue(result['success'])
        first = [e for e in self.events(directory, result) if e.get('round') == 1]
        self.assertNotIn('agent_judge', [e.get('stage') for e in first if e['event'] == 'api_request'])
        row = next(e for e in first if e['event'] == 'round_result')
        self.assertEqual(row['execution']['status'], 'not_attempted')
        self.assertEqual(row['graph_before'], row['graph_after'])
        self.assertEqual(result['warning_counts'], {})

    def test_judge_program_error_still_aborts_without_execution(self):
        answers = scripted_answers()
        answers[4] = RuntimeError('test implementation failure')
        directory, results, _ = self.run_fake(answers)
        result = results[0]
        self.assertEqual(result['termination_reason'], 'program_error')
        self.assertEqual(result['executed_actions'], 0)
        self.assertEqual(result['warning_counts'], {})
        row = next(e for e in self.events(directory, result) if e['event'] == 'round_result')
        self.assertEqual(row['graph_before'], row['graph_after'])

    def test_stage_budgets_and_effort_match_requests_and_metadata(self):
        args = ['--max_tokens', '4096', '--reasoning_max_tokens', '8192', '--judge_max_tokens', '2048',
                '--reasoning_effort', 'low', '--api_timeout', '120']
        directory, results, client = self.run_fake(scripted_answers(), extra_args=args)
        self.assertTrue(results[0]['success'])
        self.assertEqual([c['max_tokens'] for c in client.calls], [8192, 4096, 8192, 4096, 2048] * 5)
        self.assertTrue(all(c['extra_body'] == {'reasoning_effort': 'low'} for c in client.calls))
        metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        self.assertEqual(metadata['generation']['reasoning_effort'], 'low')
        self.assertEqual(metadata['request_policy']['timeout_seconds'], 120)
        caps = metadata['generation']['stage_max_tokens']
        for event in self.events(directory, results[0]):
            if event['event'] == 'api_request':
                self.assertEqual(event['parameters']['max_tokens'], caps[event['stage']])
            if event['event'] == 'api_response':
                self.assertEqual(event['max_tokens'], caps[event['stage']])
        with patch('model_client.OpenAI') as mock_client:
            create_client(self.arguments(extra_args=args))
            self.assertEqual(mock_client.call_args.kwargs['timeout'], 120)

    def test_default_effort_is_not_sent_and_invalid_json_policies_rejected(self):
        _, results, client = self.run_fake(scripted_answers())
        self.assertTrue(results[0]['success'])
        self.assertTrue(all('extra_body' not in call for call in client.calls))
        config = PEFA / 'configs/glm53_feedback_v3.json'
        args = get_args(['--config', str(config), '--task', '9'])
        self.assertEqual((args.task, args.reasoning_effort, args.reasoning_max_tokens), ([9], 'low', 8192))
        for key, value in (('reasoning_effort', 'minimal'), ('judge_policy', 'ignore_everything'),
                           ('reasoning_max_tokens', 0), ('api_timeout', -1)):
            path = Path(self.temp.name) / 'bad.json'
            path.write_text(json.dumps({'env': 'env0', 'task': [2], key: value}), encoding='utf-8')
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                get_args(['--config', str(path)])
