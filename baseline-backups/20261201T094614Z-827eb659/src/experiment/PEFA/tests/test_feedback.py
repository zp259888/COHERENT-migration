"""Protocol-v2 regressions: no network, exercise the real planner and environment."""

import json
from test_baseline import (PlannerHarness, FakeClient, scripted_answers, PEFA,
                           capability, parse_capability, parse_action, parse_oracle,
                           assess_decline, validate_references, main)


class FeedbackTests(PlannerHarness):
    def test_late_capability_completes_real_task(self):
        directory, results, _ = self.run_fake(scripted_answers(prefix='Let me analyze the state.\n\n**YES I CAN.**\nI can choose an action.'))
        self.assertEqual((results[0]['success'], results[0]['rounds'], results[0]['executed_actions']), (True, 5, 5))
        events = self.events(directory, results[0])
        self.assertTrue(all(e['result']['declarations'][0]['line'] > 1 for e in events if e['event'] == 'capability_result'))

    def test_conflicting_quoted_and_conditional_declarations(self):
        for text in ('YES I CAN.\nSORRY I CANNOT.', 'YES I CAN. SORRY I CANNOT.',
                     'If the drone lands, YES I CAN.', 'Please reply "YES I CAN."',
                     'An example:\nYES I CAN.', 'Example:\n```text\nYES I CAN.\n```',
                     'Explanation:\n> YES I CAN.', 'YES I CAN\'T.'):
            self.assertEqual(capability(text), 'unknown', text)
        self.assertEqual(parse_action(['[grab] <plate>(51)'], 'YES I CAN. SORRY I CANNOT.\n[grab] <plate>(51)')['reason'],
                         'conflicting_capability_declarations')

    def test_reference_validation_checks_second_object_and_never_fixes_ids(self):
        task = json.loads((PEFA / 'env/env0.json').read_text())[9]
        graph = task['init_graph']
        for text, reason in [('[putinto] <plate>(51) into <basket>(0)', 'object_name_id_mismatch'),
                             ('[grab] <plate>(999)', 'unknown_object_id'),
                             ('[grab] <plate>', 'missing_or_invalid_object_id'),
                             ('[grab] <plate>(x)', 'missing_or_invalid_object_id'),
                             ('[grab] <plate', 'malformed_object_reference')]:
            result = parse_oracle('Hello <robot arm>(24): Please ' + text, {2: ['robot arm', 24]}, graph)
            self.assertEqual(result['reason'], reason)
        self.assertEqual(validate_references('<dining_table> (13)', graph)['status'], 'accepted')

    def test_bad_object_reference_stops_before_agent_and_keeps_raw_instruction(self):
        bad = 'Hello <robot arm>(24): Please [grab] <plate>(0).'
        directory, results, _ = self.run_fake([bad, bad] + scripted_answers())
        self.assertTrue(results[0]['success'])
        self.assertEqual(results[0]['failure_reason_counts'], {'object_name_id_mismatch': 1})
        events = self.events(directory, results[0])
        first = [e for e in events if e.get('round') == 1]
        self.assertEqual([e['stage'] for e in first if e['event'] == 'api_request'], ['oracle_reasoning', 'oracle_extraction'])
        event = next(e for e in first if e['event'] == 'round_result')
        self.assertEqual(event['instruction'], bad)
        self.assertEqual(event['graph_before'], event['graph_after'])
        self.assertIn('bedroom', event['agent_message'])

    def test_truncated_or_empty_oracle_never_reaches_extraction(self):
        for response, expected in [({'text': '', 'finish': 'length', 'usage': {
                'prompt_tokens': 10, 'completion_tokens': 2048,
                'completion_tokens_details': {'reasoning_tokens': 2048}}}, 'output_truncated'),
                ('', 'empty_output'), ({'text': 'Hello <robot arm>(24): Please [open] <microwave>(15).',
                                       'finish': 'length'}, 'output_truncated')]:
            with self.subTest(expected=expected, response=response):
                directory, results, client = self.run_fake([response] + scripted_answers())
                self.assertTrue(results[0]['success'])
                self.assertEqual(results[0]['rounds'], 6)
                self.assertEqual(len(client.calls), 26)
                self.assertEqual(results[0]['failure_reason_counts'], {expected: 1})
                events = self.events(directory, results[0])
                first = [e for e in events if e.get('round') == 1]
                self.assertEqual([e['stage'] for e in first if e['event'] == 'api_request'], ['oracle_reasoning'])
                event = next(e for e in first if e['event'] == 'round_result')
                self.assertEqual(event['oracle_parse']['status'], 'not_attempted')
                self.assertEqual(event['failure_root']['stage'], 'oracle_reasoning')
                self.assertEqual(event['execution']['status'], 'not_attempted')
                self.assertIsNotNone(event['failure_root']['evidence']['call_id'])

    def test_all_agent_and_extraction_stages_stop_after_truncation(self):
        complete = scripted_answers()
        for index, stage in ((1, 'oracle_extraction'), (2, 'agent_reasoning'),
                             (3, 'agent_selection'), (4, 'agent_judge')):
            with self.subTest(stage=stage):
                responses = complete[:index] + [{'text': complete[index], 'finish': 'length'}] + complete
                directory, results, client = self.run_fake(responses)
                self.assertTrue(results[0]['success'])
                self.assertEqual(results[0]['failure_stage_counts'], {stage: 1})
                self.assertEqual(len(client.calls), 25 + index + 1)
                first = next(e for e in self.events(directory, results[0]) if e['event'] == 'round_result')
                self.assertEqual(first['execution']['status'], 'not_attempted')
                self.assertEqual(first['graph_before'], first['graph_after'])
                self.assertIsNone(first['action'])

    def test_handoff_decline_is_verified_and_concise_feedback_reaches_oracle(self):
        sequence = [(24, '[grab] <plate>(51)'), (22, '[takeoff_from] <livingroom floor>(5)'),
                    (22, '[movetowards] <dining table>(13)'), (22, '[land_on] <dining table>(13)'),
                    (24, '[putinto] <plate>(51) into <basket>(25)'), (22, '[takeoff_from] <dining table>(13)'),
                    (22, '[movetowards] <kitchen>(6)'), (22, '[movetowards] <high kitchen table>(35)'),
                    (22, '[land_on] <high kitchen table>(35)')]
        answers = []
        refusal = 'SORRY I CANNOT.\nThe quadrotor must land first.\n' + 'Detailed reasoning. ' * 100
        blocked = 'Hello <robot arm>(24): Please [place] <plate>(51) [in] <basket>(25).'
        for index, (robot, action) in enumerate(sequence):
            if index == 3:
                answers += [blocked, blocked, refusal]
            robot_class = 'robot arm' if robot == 24 else 'quadrotor'
            instruction = f'Hello <{robot_class}>({robot}): Please {action}.'
            answers += [instruction, instruction, 'YES I CAN.', action, 'The action satisfies the instruction.']
        directory, results, client = self.run_fake(answers, task=9)
        self.assertEqual((results[0]['success'], results[0]['rounds'], results[0]['executed_actions']), (True, 10, 9))
        self.assertEqual(results[0]['failure_counts'], {'precondition_unmet': 1})
        events = self.events(directory, results[0])
        rejected = next(e for e in events if e['event'] == 'round_result' and e['round'] == 4)
        self.assertEqual(rejected['agent_info']['model_refusal'], refusal)
        self.assertEqual(rejected['failure_root']['evidence']['source'], 'selected_agent_symbolic_observation')
        self.assertIn('must land', rejected['agent_message'])
        self.assertLess(len(rejected['agent_message']), 260)
        next_prompt = next(e for e in events if e['event'] == 'api_request' and e['round'] == 5)['messages'][-1]['content']
        self.assertIn('must land', next_prompt)
        self.assertNotIn('Detailed reasoning.', next_prompt)
        # The same model claim cannot be verified when the graph already shows a landed carrier.
        graph = rejected['graph_before']
        for node in graph['nodes']:
            if node['id'] == 22:
                node['states'] = ['LAND']
        assessment = assess_decline(blocked, graph, 24, rejected['agent_info']['action_list'])
        self.assertEqual(assessment['category'], 'agent_declined')
        conditional = blocked.replace('Please', 'Please, if possible,')
        self.assertEqual(assess_decline(conditional, rejected['graph_before'], 24, [])['category'], 'agent_declined')

    def test_feedback_rows_link_to_raw_evidence_and_preserve_unknown_states(self):
        directory, results, _ = self.run_fake([''] + scripted_answers())
        attempt = directory / results[0]['attempt_id']
        raw = self.events(directory, results[0])
        feedback = [json.loads(line) for line in (attempt / 'feedback.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(feedback), 6)
        self.assertEqual(len((attempt / 'feedback.txt').read_text(encoding='utf-8').splitlines()), 6)
        for row in feedback:
            reference = raw[row['evidence_ref']['line'] - 1]
            self.assertEqual(reference['event'], 'round_result')
            self.assertEqual(reference['decision_id'], row['decision_id'])
            self.assertEqual(row['action'], reference['action'])
            self.assertEqual(row['physical_execution'], 'not_observed')
            self.assertEqual(row['instruction_validation'], 'not_evaluated')
            self.assertNotIn('graph_before', row)
            self.assertNotIn('raw_outputs', row)
        self.assertEqual(feedback[0]['action_validation'], 'not_evaluated')
        self.assertEqual(feedback[0]['execution_status'], 'not_attempted')
        self.assertEqual(feedback[-1]['action_validation'], 'passed')
        requests = [e for e in raw if e['event'] == 'api_request']
        responses = [e for e in raw if e['event'] == 'api_response']
        self.assertEqual([e['call_id'] for e in requests], [e['call_id'] for e in responses])
        self.assertEqual(len({e['call_id'] for e in requests}), len(requests))
