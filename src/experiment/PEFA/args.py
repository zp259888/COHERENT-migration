import argparse
import os
import json
from pathlib import Path

def get_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config')
    selected, _ = pre.parse_known_args(argv)
    defaults = {}
    if selected.config:
        path = Path(selected.config).resolve()
        defaults = json.loads(path.read_text(encoding='utf-8'))
        allowed = {'config_name', 'env', 'task', 'source', 'lm_id', 'base_url', 'repeat',
                   't', 'top_p', 'max_tokens', 'n', 'oracle_prompt_path',
                   'quadrotor_prompt_path', 'robot_dog_prompt_path',
                   'robot_arm_prompt_path', 'judge_prompt_path', 'reasoning_effort',
                   'reasoning_max_tokens', 'judge_max_tokens', 'judge_policy', 'api_timeout', 'storage_mode'}
        unknown = set(defaults) - allowed
        if unknown:
            pre.error(f'Unsupported config fields: {sorted(unknown)}')
        for key in list(defaults):
            if key.endswith('_prompt_path'):
                defaults[key] = str((path.parent / defaults[key]).resolve())
    parser = argparse.ArgumentParser(description='LLM-based Heterogeneous Multi-Robot System Setting')
    parser.add_argument('--config', help='JSON experiment configuration; CLI values take precedence')
    parser.add_argument('--config_name', default='custom')
    parser.add_argument('--repeat', type=int, default=1, help='Independent runs of each selected task')

    parser.add_argument('--env', type=str, choices=['env0', 'env1', 'env2', 'env3', 'env4'],
                    help='Select a simulation environment')
    parser.add_argument('--task', type=int, nargs='+', 
                    help='Specifies the ID of the task to run. Enter at least one parameter.')
    parser.add_argument('--source', default='deepseek', choices=['deepseek', 'openai'],
                    help='Model API provider (local inference is not implemented)')
    parser.add_argument('--lm_id', default=None,
                    help='Model ID; defaults to deepseek-v4-pro for DeepSeek')
    parser.add_argument('--log_dir', default='./log', help='Experiment log directory')
    parser.add_argument('--storage_mode', default='full', choices=['full', 'compact'],
                        help='compact archives this completed run losslessly and writes small analysis indexes')
    parser.add_argument('--debug', action='store_true', default=False,
                    help='debugging mode')
    parser.add_argument('--oracle_prompt_path', default="./prompt/oracle_prompt.txt" ,
                    help='path of oracle_prompt')
    parser.add_argument('--quadrotor_prompt_path', default="./prompt/quadrotor_prompt.txt",
                    help='path of quadrotor_prompt')
    parser.add_argument('--robot_dog_prompt_path', default="./prompt/robot_dog_prompt.txt",
                    help='path of robot_dog_prompt')
    parser.add_argument('--robot_arm_prompt_path', default="./prompt/robot_arm_prompt.txt",
                    help='path of robot_arm_prompt')
    parser.add_argument('--judge_prompt_path', default="./prompt/judge_prompt.txt",
                    help='path of judge_prompt')
    parser.add_argument('--base_url', default=None, help='Override the API endpoint')
    parser.add_argument('--api_key', default='',
                    help='API key; prefer DEEPSEEK_API_KEY or OPENAI_API_KEY environment variable')
    parser.add_argument('--organization', default='', 
                    help='please enter your openai organization')
    parser.add_argument("--t", default=0, type=float)

    parser.add_argument("--top_p", default=1.0, type=float)

    parser.add_argument("--max_tokens", default=512, type=int)
    # 省略阶段预算时继承 max_tokens，保留旧配置的请求预算。
    parser.add_argument('--reasoning_max_tokens', type=int, default=None,
                        help='Token cap for Oracle and agent reasoning stages')
    parser.add_argument('--judge_max_tokens', type=int, default=None)
    parser.add_argument('--reasoning_effort', default='default', choices=['default', 'low', 'high', 'max'],
                        help='default omits the API field; GLM-5.3-Flash supports low/high/max')
    parser.add_argument('--judge_policy', default='advisory', choices=['advisory', 'required'],
                        help='advisory records Judge generation/API errors without cancelling a valid action')
    parser.add_argument('--api_timeout', default=60.0, type=float)

    parser.add_argument("--n", default=1, type=int)

    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.env is None or not args.task:
        parser.error('--env and --task are required, either in config or on the command line')
    if args.repeat < 1 or args.n != 1 or args.max_tokens < 1:
        parser.error('--repeat and --max_tokens must be positive; this planner requires --n 1')
    if any(value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1)
           for value in (args.reasoning_max_tokens, args.judge_max_tokens)):
        parser.error('Stage token caps must be positive integers')
    if not isinstance(args.api_timeout, (int, float)) or not 0 < args.api_timeout < float('inf'):
        parser.error('--api_timeout must be finite and positive')
    # argparse 的 choices 不校验 JSON set_defaults，故在这里再次检查。
    if args.reasoning_effort not in ('default', 'low', 'high', 'max'):
        parser.error('Invalid reasoning_effort in config')
    if args.judge_policy not in ('advisory', 'required'):
        parser.error('Invalid judge_policy in config')
    if args.storage_mode not in ('full', 'compact'):
        parser.error('Invalid storage_mode in config')
    if args.source == 'deepseek' and args.reasoning_effort != 'default':
        parser.error('This DeepSeek integration disables thinking; omit reasoning_effort')
    if not 0 < args.top_p <= 1 or args.t < 0:
        parser.error('Require 0 < top_p <= 1 and temperature >= 0')
    if len(set(args.task)) != len(args.task):
        parser.error('Duplicate task IDs: use --repeat instead')
    for key in ('oracle_prompt_path', 'quadrotor_prompt_path', 'robot_dog_prompt_path',
                'robot_arm_prompt_path', 'judge_prompt_path'):
        path = Path(getattr(args, key))
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        if not path.is_file():
            parser.error(f'Prompt file not found: {path}')
        setattr(args, key, str(path.resolve()))
    if args.source == 'deepseek':
        args.api_key = args.api_key or os.environ.get('DEEPSEEK_API_KEY', '')
        args.base_url = args.base_url or 'https://api.deepseek.com'
        args.lm_id = args.lm_id or 'deepseek-v4-pro'
        if args.n != 1:
            parser.error('DeepSeek integration requires --n 1')
    else:
        args.api_key = args.api_key or os.environ.get('OPENAI_API_KEY', '')
        args.base_url = args.base_url or 'https://api.openai.com/v1'
        args.lm_id = args.lm_id or 'gpt-4-0125-preview'
    return args

if __name__ == '__main__':
    args = get_args()
