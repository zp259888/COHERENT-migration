"""Read-only decision replay of existing logs; not a new model/closed-loop run."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner_protocol import parse_oracle, parse_capability, parse_action, PARSER_VERSION
from planner_feedback import generation_failure, assess_decline, failure, FEEDBACK_VERSION


def replay_attempt(directory, judge_policy='advisory'):
    directory = Path(directory)
    source = directory / 'events.jsonl'
    source_bytes = source.read_bytes()
    events = [json.loads(line) for line in source_bytes.decode('utf-8-sig').splitlines()]
    rows = []
    for number, event in enumerate(events, 1):
        if event['event'] != 'round_result':
            continue
        n = event['round']
        calls = {e['stage']: e for e in events if e['event'] in ('api_response', 'api_error') and e.get('round') == n}
        responses = {s: e for s, e in calls.items() if e['event'] == 'api_response'}
        info = event.get('agent_info') or {}
        ids = {i: [node['class_name'], node['id']] for i, node in enumerate(
            node for node in event['graph_before']['nodes'] if node['category'] == 'Agents')}
        parsed = parse_oracle(event.get('instruction') or '', ids, event['graph_before'])
        cap = parse_capability(info.get('raw_outputs', {}).get('agent_reasoning'))
        row = {'round': n, 'source_line': number, 'old_action': event['action'],
               'old_failure_reason': event['failure_reason'], 'new_outcome': None,
               'root': None, 'capability_status': cap['status'],
               'reference_issue': parsed.get('reason'), 'warnings': [], 'format_recovered': False}

        def check_generation(stage):
            if stage in calls and calls[stage]['event'] == 'api_error':
                response = calls[stage]
                return failure('api_error', response['exception_type'], stage,
                               {'call_id': response.get('call_id'), 'status_code': response.get('status_code')})
            if stage not in responses:
                return None
            response = responses[stage]
            outputs = response.get('outputs') or ['']
            return generation_failure(outputs[0], response, stage)

        # Stop at the earliest rejected stage. Later old symptoms remain visible
        # as evidence, but would not be produced by the new control flow.
        root = check_generation('oracle_reasoning') or check_generation('oracle_extraction')
        if root:
            row.update(new_outcome='generation_rejected', root=root)
        elif parsed['status'] != 'accepted':
            row.update(new_outcome='instruction_rejected', root=parsed)
        elif check_generation('agent_reasoning'):
            row.update(new_outcome='generation_rejected', root=check_generation('agent_reasoning'))
        elif cap['status'] == 'no':
            obs = event.get('observations', {})
            graph = obs.get(str(parsed['agent_index']), obs.get(parsed['agent_index'], event['graph_before']))
            root = assess_decline(event['instruction'], graph, parsed['agent_id'], info['action_list'])
            row.update(new_outcome=root['category'], root=root)
        elif cap['status'] == 'unknown':
            row.update(new_outcome='output_format_rejected', root=cap)
        elif check_generation('agent_selection'):
            row.update(new_outcome='generation_rejected', root=check_generation('agent_selection'))
        elif 'agent_selection' not in responses:
            row['new_outcome'] = 'would_request_action_selection'
        else:
            selected = parse_action(info['action_list'], responses['agent_selection']['outputs'][0])
            row.update(new_outcome='action_accepted' if selected['action'] else 'action_rejected',
                       replay_action=selected['action'], parse=selected,
                       format_recovered=bool(selected.get('format_recovered')))
            # 只在动作本身有效时应用 Judge 策略；离线回放不改变旧状态图，也不声称执行成功。
            judge_issue = check_generation('agent_judge') if selected['action'] else None
            if judge_issue:
                if judge_policy == 'required':
                    row.update(new_outcome='generation_rejected', root=judge_issue)
                else:
                    row.update(new_outcome='would_dispatch_with_judge_warning', warnings=[judge_issue])
        rows.append(row)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == hashlib.sha256(source_bytes).hexdigest()
    return {'attempt_id': directory.name, 'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
            'rounds': len(rows), 'format_recoveries': sum(row['format_recovered'] for row in rows),
            'outcomes': dict(Counter(row['new_outcome'] for row in rows)), 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument('--batch-dir')
    source_group.add_argument('--attempt-dir', help='One attempt directory containing events.jsonl')
    parser.add_argument('--judge-policy', choices=['advisory', 'required'], default='advisory')
    parser.add_argument('--task', type=int, default=9)
    parser.add_argument('--output', help='New report path; existing files and source logs are never overwritten')
    args = parser.parse_args()
    source = Path(args.batch_dir or args.attempt_dir).resolve()
    paths = sorted(source.glob(f'*-task{args.task}-repeat*')) if args.batch_dir else [source]
    if not paths:
        parser.error('No matching attempts found')
    report = {'kind': 'offline_decision_replay', 'parser_version': PARSER_VERSION,
              'feedback_version': FEEDBACK_VERSION, 'judge_policy': args.judge_policy,
              'closed_loop_simulation': False, 'api_calls': 0,
              'note': 'Per-round parsing on OLD observations only. Accepted/would-dispatch is not execution or new task success. Token-budget changes are not simulated.',
              'attempts': [replay_attempt(path, args.judge_policy) for path in paths]}
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        destination = Path(args.output).resolve()
        if destination.is_relative_to(source):
            parser.error('Write the report outside the original batch directory')
        with destination.open('x', encoding='utf-8') as handle:
            handle.write(output)
    else:
        print(output)
    for attempt in report['attempts']:
        print(attempt['attempt_id'], attempt['outcomes'], file=sys.stderr)


if __name__ == '__main__':
    main()
