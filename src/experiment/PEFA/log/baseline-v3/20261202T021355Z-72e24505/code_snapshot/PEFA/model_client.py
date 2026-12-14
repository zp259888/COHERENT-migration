"""Shared API configuration for the planner and robot agents."""

import warnings
import time
import uuid

from openai import OpenAI, DefaultHttpxClient


def create_client(args):
    if not args.api_key:
        variable = 'DEEPSEEK_API_KEY' if args.source == 'deepseek' else 'OPENAI_API_KEY'
        raise ValueError(f'Missing API key: set {variable} before running a task')
    options = dict(api_key=args.api_key, base_url=args.base_url,
                   timeout=getattr(args, 'api_timeout', 60.0), max_retries=0)
    if args.source == 'openai' and args.organization:
        options['organization'] = args.organization
    if args.source == 'deepseek':
        # Ignore shell proxy settings for both planner and robot API calls.
        options['http_client'] = DefaultHttpxClient(trust_env=False)
        warnings.warn('DeepSeek cost is not calculated; legacy cost=0 does not mean free.',
                      stacklevel=2)
    return OpenAI(**options)


def request_params(source, sampling_params, args=None):
    params = dict(sampling_params)
    if source == 'deepseek':
        # Existing callers consume one text answer, not reasoning history.
        params.pop('n', None)
        params['extra_body'] = {'thinking': {'type': 'disabled'}}
    else:
        effort = getattr(args, 'reasoning_effort', 'default')
        if effort != 'default':
            # extra_body 透传至兼容 API，避免依赖特定 OpenAI SDK 的枚举版本。
            # GLM-5.3(-Flash) 不支持 disabled；low 只是降低推理强度，不是关掉思考。
            params['extra_body'] = {'reasoning_effort': effort}
    return params


def traced_completion(owner, client, messages, sampling_params):
    """Record every HTTP attempt, including backoff retries, without headers/keys."""
    recorder = getattr(owner.args, 'recorder', None)
    params = request_params(owner.source, sampling_params, owner.args)
    stage = getattr(owner, 'request_stage', 'unspecified')
    call_id = uuid.uuid4().hex
    owner.last_call_id = call_id
    owner.last_generation = None
    started = time.perf_counter()
    if recorder:
        recorder.event('api_request', call_id=call_id, stage=stage, model=owner.lm_id,
                       messages=messages, parameters=params)
    try:
        response = client.chat.completions.create(model=owner.lm_id, messages=messages, **params)
    except Exception as exc:
        if recorder:
            recorder.event('api_error', call_id=call_id, stage=stage, exception_type=type(exc).__name__,
                           error=str(exc), status_code=getattr(exc, 'status_code', None),
                           duration_seconds=time.perf_counter() - started)
        raise
    usage = response.usage.model_dump() if response.usage is not None else None
    owner.last_generation = dict(call_id=call_id, response_id=response.id, stage=stage,
                                 finish_reasons=[c.finish_reason for c in response.choices],
                                 usage=usage, max_tokens=params.get('max_tokens'),
                                 reasoning_effort=(params.get('extra_body') or {}).get('reasoning_effort', 'default'))
    if recorder:
        recorder.event('api_response', call_id=call_id, stage=stage, response_id=response.id, model=response.model,
                       usage=usage, finish_reasons=[c.finish_reason for c in response.choices],
                       max_tokens=params.get('max_tokens'),
                       outputs=[c.message.content for c in response.choices],
                       duration_seconds=time.perf_counter() - started)
    return response
