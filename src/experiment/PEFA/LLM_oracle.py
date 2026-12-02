import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner_protocol import parse_oracle, ProtocolParseError
from planner_feedback import (failure, generate_text, GenerationRejected, failure_feedback,
                              compact_feedback)
from experiment_record import goal_progress, validate_action_effect
ORACLE_EXTRACT_SUFFIX = 'Extract from the above paragraph the content of the format "Hello <class name>(id): message.". Then output the contents of this section. Be careful not to output any superfluous content, exactly in the format given. If the above paragraph is not exactly formatted as "Hello <class name>(id): #message#.", output similar content in this format. As an example, the output might read: "Hello <robot dog>(0): please movetowards the <door>(1), and then open the <door>(1)". If this format does not appear in the preceding text, please summarize the above content into this format for output. To emphasize once again, the names of all objects and agent robots must be enclosed in <>, and the (id) must not be omitted. Class name missing <> and (id) should be completed with these elements. Please strictly follow this format in the output content.'

import copy
from openai import OpenAIError,OpenAI
import backoff
from model_client import create_client, request_params, traced_completion
import traceback

# @ray.remote
class ArenaMP(object):
    def __init__(self, environment_fn, agent_fn, args , run_predefined_actions=False):
        # run_predefined_actions is a parameter that you can use predefined_actions.json to strictly set the agents' actions instead of using algorithm to calculate the action.

        self.env_fn = environment_fn
        self.agents = agent_fn
        self.args = args
        self.num_agents = len(agent_fn)
        self.task_goal = None
        self.record_dir = f'{args.log_dir}/{args.env}.txt'
        self.debug = args.debug
        print("Init Env")
        self.env = environment_fn()
        self.run_predefined_actions = run_predefined_actions

        self.oracle_prompt_path = args.oracle_prompt_path
        self.quadrotor_prompt_path = args.quadrotor_prompt_path
        self.robot_dog_prompt_path = args.robot_dog_prompt_path
        self.robot_arm_prompt_path = args.robot_arm_prompt_path

        self.dialogue_history = ""
        self.total_dialogue_history = []
        self.chat = True
        self.source = args.source
        self.lm_id = args.lm_id
        # self.lm_id = 'gpt-3.5-turbo-1106'
        self.device = None
        self.sampling_parameters = None
        self.total_cost = 0

        self.last_done = False
        self.last_task_results = None
        self.last_satisfied = None
        self.last_unsatisfied = None
        self.costdict = {}


        if self.source in ('deepseek', 'openai'):
            api_key = args.api_key # your openai api key
            organization=args.organization # your openai organization

            client = create_client(args)
            if self.chat:
                self.sampling_params = {
                    "max_tokens": args.max_tokens,
                    "temperature": args.t,
                    "top_p": args.top_p,
                    "n": args.n
                }

        def lm_engine( source, lm_id, device):

            @backoff.on_exception(backoff.expo, OpenAIError, max_tries=3,
                giveup=lambda e: getattr(e, "status_code", None) in (400, 401, 403, 404, 422))
            def _generate(prompt, sampling_params):
                usage = 0
                if source in ('deepseek', 'openai'):
                    try:
                        if self.chat:
                            prompt = [{"role":"system", "content":"You are a helper assistant."}] + prompt
                            response = traced_completion(self, client, prompt, sampling_params)
                            generated_samples = [(response.choices[i].message.content or "") for i in
                                                    range(sampling_params['n'])]
                            if 'gpt-4-0125-preview' in self.lm_id:
                                usage = response.usage.prompt_tokens * 0.01 / 1000 + response.usage.completion_tokens * 0.03 / 1000
                            elif 'gpt-3.5-turbo-1106' in self.lm_id:
                                usage = response.usage.prompt_tokens * 0.0015 / 1000 + response.usage.completion_tokens * 0.002 / 1000
                        # mean_log_probs = [np.mean(response['choices'][i]['logprobs']['token_logprobs']) for i in
                        # 				  range(sampling_params['n'])]
                        else:
                            raise ValueError(f"{lm_id} not available!")
                    except OpenAIError as e:
                        print(type(e).__name__)
                        raise e

                else:
                    raise ValueError("invalid source")
                return generated_samples, usage

            return _generate

        self.generator = lm_engine(self.source, self.lm_id, self.device)

    def get_actions(self, obs, chat_agent_info):

        for id, agent in enumerate(self.agents):
            if agent.agent_node["id"] == chat_agent_info["id"]:

                action, message, info = agent.get_action(obs[id], chat_agent_info, self.env.task_goal)

        return action, message, info

    def agent_obs2text(self, observation, agent_id):
        text = ""
        observation = observation[agent_id]

        id2node = {node['id']: node for node in observation["nodes"]}
        agent_class = id2node[int(self.env.id_name_dict[agent_id][1])]["class_name"]
        with_quadrotor_id = None
        for node in observation["nodes"]:
            if node["category"] == "Agents" and self.env.id_name_dict[agent_id][1] == node["id"]:
                # agent_node = node
                text += "I am <" + node["class_name"] +">(" + str(node["id"]) + "). "
                if len(node['states']) != 0:
                    states = ', '.join(node['states'])
                    text += "Now my state is: " + states + ". "
                for edge in observation["edges"]:
                    if edge["from_id"] == node["id"]:
                        text += "I am " + edge["relation_type"] + " the <" + id2node[edge["to_id"]]["class_name"] + ">(" + str(edge["to_id"]) + "). "
                    if edge["relation_type"] == "WITH":
                        with_quadrotor_id = edge["to_id"]
                text += '\n'


        for node in observation["nodes"]:
            if node["category"] == "Rooms" and node["id"] == observation["agent_in_room_id"]:
                text += "Now I am in the <"+ node["class_name"] +">(" + str(node["id"]) + "). In this room, I can see : \n"
        for node in observation["nodes"]:
            if node["id"] != self.env.id_name_dict[agent_id][1] and node["category"] != "Rooms":
                text += "<" + node["class_name"] +">(" + str(node["id"]) + "). "
                if len(node['properties']) != 0:
                    properties = ', '.join(node['properties'])
                    text += "Its properties are: " + properties + ". "
                if len(node['states']) !=0 :
                    states = ', '.join(node['states'])
                    text += "Now its state is: " + states + ". \n"
                else:
                    text += '\n'
        text += "These objects have a certain position relationship with each other: \n"
        for node in observation["nodes"]:
            if node["id"] != self.env.id_name_dict[agent_id][1] and node["category"] != "Rooms":
                for edge in observation["edges"]:
                    if edge["from_id"] == node["id"]:
                    # if edge["from_id"] == node["id"] and edge["relation_type"] != "WITH" : #WITH is exclusive to quadrotor and basket
                        if edge["from_id"] == with_quadrotor_id and agent_class == 'quadrotor':
                            text += "The <" + node["class_name"] +">(" + str(node["id"]) + ") is with me LAND " + edge["relation_type"] + " the <" + id2node[edge["to_id"]]["class_name"] + ">(" + str(edge["to_id"]) + "). \n"
                        elif edge["relation_type"] == "LEADING TO":
                            text += "The <" + node["class_name"] +">(" + str(node["id"]) + ") is " + edge["relation_type"] + " the <" + id2node[edge["to_id"]]["class_name"] + ">(" + str(edge["to_id"]) + "). \n"
                        else:
                            text += "The <" + node["class_name"] +">(" + str(node["id"]) + ") is " + edge["relation_type"] + " the <" + id2node[edge["to_id"]]["class_name"] + ">(" + str(edge["to_id"]) + "). \n"
        for edge in observation["edges"]:
            if edge["relation_type"] == "WITH" and agent_class == 'quadrotor':
                in_basket = False
                text += "I have a <" + id2node[edge["to_id"]]["class_name"] + ">(" + str(edge["to_id"]) + ") with me. "
                for edges in observation["edges"]:
                    if edges["to_id"] == edge["to_id"] and edges["relation_type"] == "INSIDE" :
                        text += "<" + id2node[edges["from_id"]]["class_name"] + ">("+ str(edges["from_id"]) + ") is in my <" + id2node[edge["to_id"]]["class_name"] + ">(" + str(edge["to_id"]) + "). \n"
                        in_basket = True
                if in_basket == False:
                    text += "But nothing is in my <" + id2node[edge["to_id"]]["class_name"] + ">(" + str(edge["to_id"]) + "). \n"
            if edge["relation_type"] == "HOLD" and agent_class != 'quadrotor':
                text += "I am holding a <" + id2node[edge["to_id"]]["class_name"] + ">(" + str(edge["to_id"]) + ") in my hand. \n"
        # print(text)
        return text

    def write_log_to_file(self,log_message, file_name = None):
        file_name = self.record_dir
        recorder = getattr(self.args, 'recorder', None)
        if recorder:
            log_message = recorder.clean(log_message)
        with open(file_name, 'a', encoding='utf-8') as file:
            file.write(log_message + '\n')

    def step(self):
        round_number = self.env.steps + 1
        recorder = getattr(self.args, 'recorder', None)
        if recorder:
            recorder.context['round'] = round_number
        before = copy.deepcopy(self.env.graph)
        event = {'round': round_number, 'oracle_raw': None, 'instruction': None,
                 'decision_id': f"{recorder.context.get('attempt_id', 'attempt') if recorder else 'attempt'}:round-{round_number}",
                 'oracle_parse': {'status': 'not_attempted'}, 'agent_index': None,
                 'agent_id': None, 'action': None, 'agent_info': None,
                 'failure_category': None, 'failure_reason': None, 'failure_root': None, 'generation': {},
                 'warnings': [],
                 'execution': {'status': 'not_attempted', 'backend': 'symbolic_graph'},
                 'subtask_validation': {'status': 'not_evaluated'},
                 'graph_before': before}
        stage = 'observation'
        done, results, satisfied, unsatisfied = (self.last_done, self.last_task_results,
                                                self.last_satisfied, self.last_unsatisfied)
        agent_message = ''
        self.subgoal = None
        self.abort_reason = None
        try:
            obs = self.env.get_observations()
            obs_text = '\n'.join(self.agent_obs2text(obs, i) for i in range(self.num_agents))
            event['observations'] = copy.deepcopy(obs)
            prompt = Path(self.oracle_prompt_path).read_text(encoding='utf-8')
            for key, value in (('#AGENT_OBSERVATIONS#', obs_text), ('#TASK_GOAL#', self.env.goal_instruction),
                               ('#NUMBER_AGENTS#', str(self.env.num_agent)), ('#DIALOGUE_HISTORY#', self.dialogue_history)):
                prompt = prompt.replace(key, value)
            self.write_log_to_file(f'Task {self.env.task_id}, round {round_number}\nOBSERVATIONS:\n{obs_text}')
            stage = self.request_stage = 'oracle_reasoning'
            message, metadata = generate_text(self, stage, [{'role': 'user', 'content': prompt}])
            event['generation'][stage] = metadata
            event['oracle_raw'] = message
            self.total_dialogue_history.append('Oracle: ' + message)
            self.write_log_to_file('Oracle: ' + message)
            stage = self.request_stage = 'oracle_extraction'
            extract = message + '\n' + ORACLE_EXTRACT_SUFFIX
            self.subgoal, metadata = generate_text(self, stage, [{'role': 'user', 'content': extract}])
            event['generation'][stage] = metadata
            event['instruction'] = self.subgoal
            self.write_log_to_file('Extracted instruction: ' + self.subgoal)
            stage = 'oracle_parse'
            parsed = parse_oracle(self.subgoal, self.env.id_name_dict, self.env.graph)
            event['oracle_parse'] = parsed
            if parsed['status'] != 'accepted':
                event.update(agent_id=parsed.get('agent_id'), agent_index=parsed.get('agent_index'))
                evidence = copy.deepcopy(parsed.get('reference_validation', parsed))
                evidence['call_id'] = metadata.get('call_id')
                root = failure('instruction_invalid', parsed['reason'], 'oracle_parse', evidence)
                event['failure_root'] = root
                agent_message = failure_feedback(root, event['agent_id'])
            else:
                index, real_id, class_name = parsed['agent_index'], parsed['agent_id'], parsed['class_name']
                event.update(agent_index=index, agent_id=real_id)
                path = {'quadrotor': self.quadrotor_prompt_path, 'robot dog': self.robot_dog_prompt_path,
                        'robot arm': self.robot_arm_prompt_path}[class_name.replace('_', ' ')]
                chat_info = {'class_name': class_name, 'id': real_id, 'instruction': self.subgoal,
                             'observation': self.agent_obs2text(obs, index), 'prompt_path': path,
                             'state_graph': obs[index]}
                stage = 'agent_planning'
                action, agent_message, info = self.get_actions(obs, chat_info)
                event.update(action=action, agent_info=copy.deepcopy(info['LLM']))
                event['warnings'] = copy.deepcopy(info['LLM'].get('warnings', []))
                self.format_recoveries += bool((info['LLM'].get('parse') or {}).get('format_recovered'))
                if action is None:
                    event['failure_root'] = info['LLM']['failure_root']
                else:
                    self.valid_actions += 1
                    # Dispatch count includes attempted transitions that raise an exception.
                    stage = 'execution'
                    self.executed_actions += 1
                    event['execution']['status'] = 'started'
                    done, results, satisfied, unsatisfied, _ = self.env.step(class_name, real_id, action, self.task_goal)
                    self.completed_transitions += 1
                    event['execution']['status'] = 'returned'
                    self.last_done, self.last_task_results = done, results
                    self.last_satisfied, self.last_unsatisfied = satisfied, unsatisfied
                    stage = 'subtask_validation'
                    event['subtask_validation'] = validate_action_effect(self.env.graph, real_id, action)
                    if event['subtask_validation']['status'] == 'failed':
                        event['failure_root'] = failure('subtask_validation_failed',
                            'selected_action_symbolic_effect_not_observed', stage, event['subtask_validation'])
                    agent_message = f"Robot({real_id}): EXECUTED {action}; symbolic_effect={event['subtask_validation']['status']}."
        except GenerationRejected as exc:
            event['failure_root'] = exc.root
            event['generation'][exc.root['stage']] = exc.metadata
            if exc.root['stage'] == 'oracle_reasoning':
                event['oracle_raw'] = exc.raw_output
            else:
                event['instruction'] = self.subgoal = exc.raw_output
            self.write_log_to_file(f"{exc.root['stage']} (rejected): {exc.raw_output}")
            agent_message = failure_feedback(exc.root)
        except OpenAIError as exc:
            active = self.agents[event['agent_index']].LLM if stage == 'agent_planning' else self
            event['failure_root'] = failure('api_error', type(exc).__name__, getattr(active, 'request_stage', stage),
                                           {'status_code': getattr(exc, 'status_code', None),
                                            'call_id': getattr(active, 'last_call_id', None)})
            event['error'] = str(exc)
            # Preserve the incomplete stage in API events; stop this attempt, continue the batch.
            self.abort_reason = 'api_error'
            agent_message = f'No action completed: API error during {stage}.'
        except Exception as exc:
            category = 'execution_error' if stage == 'execution' else ('parse_error' if stage == 'oracle_parse' else 'program_error')
            if isinstance(exc, ProtocolParseError):
                category = 'parse_error'
            event.update(failure_root=failure(category, type(exc).__name__, getattr(exc, 'stage', stage)),
                         error=str(exc), traceback=traceback.format_exc())
            if stage == 'execution':
                event['execution']['status'] = 'raised_exception'
                event['execution']['partial_state_possible'] = True
            self.abort_reason = category
            agent_message = f'{category} during {stage}; inspect the recorded exception.'
        # One decision cycle is always one round, irrespective of dispatch/parse outcome.
        self.env.steps = round_number
        if event['failure_root']:
            event.update(failure_category=event['failure_root']['category'], failure_reason=event['failure_root']['reason'])
        event.update(stage=stage, graph_after=copy.deepcopy(self.env.graph),
                     goal_progress=goal_progress(self.env.graph, self.task_goal),
                     task_complete=bool(done), agent_message=agent_message,
                     physical_execution_observed=False)
        if event['failure_category']:
            self.failure_counts[event['failure_category']] += 1
            self.failure_reason_counts[event['failure_reason']] += 1
            self.failure_stage_counts[event['failure_root']['stage']] += 1
        # 同一轮可以“动作已执行 + Judge 不可用”。诊断与失败计数彼此独立，
        # 简洁反馈只给出阶段/原因；原始异常、调用 ID 和用量留在 events 中。
        for warning in event['warnings']:
            self.warning_counts[f"{warning['stage']}/{warning['reason']}"] += 1
        if event['warnings']:
            agent_message += ' Diagnostic: ' + ', '.join(
                f"{w['stage']}/{w['reason']}" for w in event['warnings']) + '.'
            event['agent_message'] = agent_message
        self.total_dialogue_history.append(agent_message)
        self.dialogue_history = '\n'.join([f'[{i+1}]、{item}' for i, item in enumerate(self.total_dialogue_history)][-10:])
        self.write_log_to_file(f'Action: {event["action"]}\nFailure: {event["failure_category"]} / {event["failure_reason"]}\n{agent_message}')
        if recorder:
            # Context already contains round; avoid passing that key twice.
            line = recorder.event('round_result', **{k: v for k, v in event.items() if k != 'round'})
            recorder.feedback(compact_feedback(event), line)
        self.last_event = event
        return done, results, satisfied, unsatisfied, [event['agent_index']], event['action'], agent_message, round_number



    def run(self):
        self.task_goal = copy.deepcopy(self.env.task_goal)
        self.valid_actions = self.executed_actions = self.completed_transitions = 0
        self.failure_counts = Counter()
        self.failure_reason_counts = Counter()
        self.failure_stage_counts = Counter()
        self.warning_counts = Counter()
        self.format_recoveries = 0
        self.abort_reason = None
        saved_info = []
        success = False
        while True:
            done, _, satisfied, unsatisfied, agent_index, action, message, steps = self.step()
            saved_info.append({'task_id': self.env.task_id, 'env_id': self.env.env_id,
                               'step': steps, 'subgoal': self.subgoal, 'agent_id': agent_index[0],
                               'action': action, 'agent_message': message,
                               'satisfied': copy.deepcopy(satisfied), 'unsatisfied': copy.deepcopy(unsatisfied),
                               'env_graph': copy.deepcopy(self.env.graph),
                               'failure_category': self.last_event['failure_category'],
                               'failure_reason': self.last_event['failure_reason'],
                               'decision_id': self.last_event['decision_id']})
            if self.abort_reason:
                self.termination_reason = self.abort_reason
                break
            # Retain the legacy budget exactly, including its diagnostic (2*GT+1)th round.
            if steps > 2 * self.env.ground_truth_step_num:
                self.termination_reason = 'round_budget_exceeded'
                break
            if done:
                success = True
                self.termination_reason = 'task_success'
                break
        saved_info[-1]['is_finished'] = success
        self.write_log_to_file(f'success: {success}; rounds: {steps}; executed_actions: {self.executed_actions}; termination: {self.termination_reason}')
        return success, steps, saved_info


    def update_dict(self,key, value, my_dict):

        my_dict[key] = value
        return my_dict
