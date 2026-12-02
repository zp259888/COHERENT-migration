"""PEFA baseline runner: isolated repeats and reproducible experiment records."""

import copy
import csv
import json
from collections import Counter
from pathlib import Path

from args import get_args
from experiment_record import Recorder, goal_progress, start_run, summarize
from get_env_info import Get_env_info
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner_protocol import PARSER_VERSION


def build_arena(task_id, source_task, args):
    from LLM_agent import LLM_agent
    from LLM_oracle import ArenaMP
    # Environment and agents share THIS attempt's graph, never the source dataset.
    task = copy.deepcopy(source_task)
    graph = task['init_graph']
    nodes = [n for n in graph['nodes'] if n['category'] == 'Agents']
    agents = [[n['class_name'], n['id']] for n in nodes]
    def env_fn():
        return Get_env_info(task_id=task_id, env_id=task['env_id'], task_name=task['task_name'],
                            graph=graph, task_goal=task['task_goal'],
                            goal_instruction=task['goal_instruction'],
                            ground_truth_step_num=task['ground_truth_step_num'],
                            agent=agents, num_agent=len(agents))
    robot_agents = [LLM_agent(i, args, n, graph) for i, n in enumerate(nodes)]
    return ArenaMP(env_fn, robot_agents, args)


def validate_tasks(data, task_ids):
    for task_id in task_ids:
        if task_id < 0 or task_id >= len(data):
            raise ValueError(f'Task index {task_id} is outside 0..{len(data)-1}')
        task = data[task_id]
        ids = [n['id'] for n in task['init_graph']['nodes']]
        duplicates = [k for k, count in Counter(ids).items() if count > 1]
        if duplicates:
            raise ValueError(f'Task {task_id}: duplicate node IDs {duplicates}; fix the dataset before comparing runs')
        known = set(ids)
        if any(e['from_id'] not in known or e['to_id'] not in known for e in task['init_graph']['edges']):
            raise ValueError(f'Task {task_id}: edge refers to a missing node')
        if task['ground_truth_step_num'][0] < 1:
            raise ValueError(f'Task {task_id}: invalid GT step budget')


def api_totals(directory):
    totals = {'requests': 0, 'responses': 0, 'errors': 0, 'prompt_tokens': 0,
              'completion_tokens': 0, 'usage_missing_responses': 0, 'truncated_responses': 0,
              'empty_responses': 0, 'reasoning_tokens': 0, 'reasoning_usage_missing_responses': 0}
    events = Path(directory) / 'events.jsonl'
    if events.exists():
        for line in events.read_text(encoding='utf-8').splitlines():
            event = json.loads(line)
            if event['event'] == 'api_request':
                totals['requests'] += 1
            elif event['event'] == 'api_error':
                totals['errors'] += 1
            elif event['event'] == 'api_response':
                totals['responses'] += 1
                usage = event.get('usage') or {}
                totals['truncated_responses'] += 'length' in event.get('finish_reasons', [])
                totals['empty_responses'] += not any(event.get('outputs') or [])
                reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
                if reasoning is None:
                    totals['reasoning_usage_missing_responses'] += 1
                else:
                    totals['reasoning_tokens'] += reasoning
                if usage.get('prompt_tokens') is None or usage.get('completion_tokens') is None:
                    totals['usage_missing_responses'] += 1
                for key in ('prompt_tokens', 'completion_tokens'):
                    totals[key] += usage.get(key) or 0
    totals['billing_cost'] = None
    return totals


def run_experiment(args, arena_factory=build_arena):
    data_path = Path(__file__).resolve().parent / 'env' / f'{args.env}.json'
    data = json.loads(data_path.read_text(encoding='utf-8'))
    validate_tasks(data, args.task)
    batch = start_run(args, data_path, PARSER_VERSION)
    print(f'Experiment directory: {batch.directory}')
    results = []
    for repetition in range(1, args.repeat + 1):
        for task_id in args.task:
            attempt_id = f'{args.env}-task{task_id}-repeat{repetition:02d}'
            attempt_args = copy.copy(args)
            attempt_args.log_dir = str(batch.directory / attempt_id)
            recorder = Recorder(attempt_args.log_dir, args.api_key,
                                {**batch.context, 'attempt_id': attempt_id, 'task_id': task_id,
                                 'env': args.env, 'repetition': repetition})
            attempt_args.recorder = recorder
            recorder.write_json('task.json', data[task_id])
            recorder.event('attempt_start', initial_goals=goal_progress(data[task_id]['init_graph'], data[task_id]['task_goal']))
            arena = None
            try:
                arena = arena_factory(task_id, data[task_id], attempt_args)
                success, rounds, saved_info = arena.run()
                result = {'attempt_id': attempt_id, 'task_id': task_id, 'repetition': repetition,
                          'success': bool(success), 'rounds': rounds,
                          'valid_actions': arena.valid_actions, 'executed_actions': arena.executed_actions,
                          'completed_transitions': arena.completed_transitions,
                          'no_action_rounds': rounds - arena.executed_actions,
                          'termination_reason': arena.termination_reason,
                          'failure_counts': dict(arena.failure_counts),
                          'failure_reason_counts': dict(arena.failure_reason_counts),
                          'failure_stage_counts': dict(arena.failure_stage_counts),
                          'warning_counts': dict(arena.warning_counts),
                          'format_recoveries': arena.format_recoveries,
                          'gt_steps': arena.env.ground_truth_step_num}
                recorder.write_json('trajectory.json', saved_info)
            except Exception as exc:
                # An unexpected setup/program error must not erase preceding attempts.
                rounds = arena.env.steps if arena else 0
                result = {'attempt_id': attempt_id, 'task_id': task_id, 'repetition': repetition,
                          'success': False, 'rounds': rounds,
                          'valid_actions': getattr(arena, 'valid_actions', 0),
                          'executed_actions': getattr(arena, 'executed_actions', 0),
                          'completed_transitions': getattr(arena, 'completed_transitions', 0),
                          'termination_reason': 'setup_or_program_error',
                          'failure_counts': dict(Counter(getattr(arena, 'failure_counts', {})) + Counter({'program_error': 1})),
                          'failure_reason_counts': dict(Counter(getattr(arena, 'failure_reason_counts', {})) + Counter({type(exc).__name__: 1})),
                          'failure_stage_counts': dict(Counter(getattr(arena, 'failure_stage_counts', {})) + Counter({'setup_or_program': 1})),
                          'warning_counts': dict(getattr(arena, 'warning_counts', {})),
                          'format_recoveries': getattr(arena, 'format_recoveries', 0),
                          'no_action_rounds': rounds - getattr(arena, 'executed_actions', 0), 'exception_type': type(exc).__name__,
                          'error': str(exc), 'gt_steps': data[task_id]['ground_truth_step_num'][0]}
            result['api'] = api_totals(recorder.directory)
            recorder.write_json('result.json', result)
            recorder.event('attempt_end', result=result)
            results.append(result)
            summary = summarize(results)
            summary['by_task'] = {str(t): summarize([r for r in results if r['task_id'] == t]) for t in args.task}
            batch.write_json('summary.json', summary)
            fields = ['attempt_id', 'task_id', 'repetition', 'success', 'rounds', 'valid_actions',
                      'executed_actions', 'completed_transitions', 'termination_reason']
            with (batch.directory / 'summary.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(results)
            print(f'{attempt_id}: success={result["success"]}; rounds={result["rounds"]}; '
                  f'executed_actions={result["executed_actions"]}; {result["termination_reason"]}')
    if args.storage_mode == 'compact':
        from log_storage import compact_new_run
        directory = compact_new_run(batch.directory)
        print(f'Compact experiment directory: {directory}')
        return directory, results
    return batch.directory, results


if __name__ == '__main__':
    run_experiment(get_args())
