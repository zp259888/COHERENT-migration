"""Shared, deterministic output parsing. No model calls or guessed actions."""

import re
from pathlib import Path
from planner_feedback import (failure, generate_text, GenerationRejected, validate_references,
                              assess_decline, failure_feedback)

PARSER_VERSION = "coherent-protocol-2"


class ProtocolParseError(RuntimeError):
    """Unexpected parser implementation failure, distinct from rejected input."""
    stage = 'agent_action_parse'


def plain_text(text):
    """Remove presentation markup without changing object names/IDs."""
    text = text if isinstance(text, str) else ""
    text = re.sub(r"^\s*```[^\n]*\n|\n\s*```\s*$", "", text.strip())
    text = re.sub(r"\*\*|__|`", "", text)
    return re.sub(r"^\s*(?:>\s*|#{1,6}\s+)", "", text).strip()


def parse_capability(text):
    """Accept explicit declarations at line/sentence starts, including a conclusion.

    Quoted examples and conditional prose are not declarations. Conflicting
    affirmative and negative declarations always reject the response.
    """
    original = text if isinstance(text, str) else ""
    outer_fence = re.fullmatch(r"\s*```[^\n]*\n([\s\S]*?)\n\s*```\s*", original)
    if outer_fence:
        original = outer_fence.group(1)
    else:
        original = re.sub(r"```[\s\S]*?```", "", original)
    clean = plain_text(original)
    declarations = []
    previous = ""
    for number, line in enumerate(clean.splitlines()):
        line = re.sub(r"^\s*(?:#{1,6}\s+|[-*]\s+)", "", line).strip()
        if not line:
            continue
        example = bool(re.search(r"\b(?:example|template|format)\b.*:\s*$", previous, re.I))
        previous = line
        if example or line.startswith(('"', "'", ">", "“")):
            continue
        line = re.sub(r"^(?:conclusion|answer)\s*:\s*", "", line, flags=re.I)
        for match in re.finditer(r"(?:^|(?<=[.!?])\s+)(YES\s+I\s+CAN|SORRY\s*,?\s*I\s+CANNOT)(?=[.!,:\s]|$)", line, re.I):
            value = "yes" if match.group(1).upper().startswith("YES") else "no"
            declarations.append({"value": value, "line": number + 1, "text": match.group(1)})
    values = {d["value"] for d in declarations}
    status = next(iter(values)) if len(values) == 1 else "unknown"
    reason = None if len(values) == 1 else ("conflicting_capability_declarations" if values else "missing_capability_declaration")
    return {"status": status, "reason": reason, "declarations": declarations,
            "method": "explicit_declaration_lines", "parser_version": PARSER_VERSION}


def capability(text):
    return parse_capability(text)["status"]


def canonical(text):
    text = plain_text(text).replace("_", " ").lower()
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s*([<>\[\]():])\s*", r"\1", text).strip()


def parse_action(actions, text):
    """Accept a single candidate or option; reject ambiguity and conflicts.

    Returns the ORIGINAL candidate string so downstream syntax stays unchanged.
    A rejected model response is not an exception in the parsing program.
    """
    def result(action=None, reason=None, method=None):
        return {"status": "accepted" if action else "rejected", "action": action,
                "reason": reason, "method": method, "parser_version": PARSER_VERSION}

    if not actions:
        return result(reason="no_available_actions")
    clean = plain_text(text)
    if not clean:
        return result(reason="empty_output")
    declaration = parse_capability(clean)
    if declaration["reason"] == "conflicting_capability_declarations":
        return result(reason=declaration["reason"])
    if declaration["status"] == "no":
        return result(reason="agent_declined")
    normalized = canonical(clean)
    matches = list(dict.fromkeys(a for a in actions if canonical(a) in normalized))
    # Option labels are accepted only at the start or as a standalone answer.
    option = re.match(r"^(?:(?:option|answer)\s*:?\s*)?(?:\(([A-Z])\)|([A-Z]))(?:[.:,]|\s|$)", clean, re.I)
    index = None
    if option:
        index = ord((option.group(1) or option.group(2)).upper()) - ord("A")
        tail = clean[option.end():].strip()
        # 'I think ...' is prose, not an option. Only a bare option or action follows.
        if tail and not re.match(r"^(?:\[|<)", tail):
            index = None
    if len(matches) > 1:
        return result(reason="ambiguous_actions")
    if index is not None and index >= len(actions):
        return result(reason="option_out_of_range")
    if matches:
        # Do not silently execute a candidate embedded in a multi-action answer.
        if len(re.findall(r"\[[^\]]+\]", clean)) != 1:
            return result(reason="ambiguous_actions")
        if index is not None and actions[index] != matches[0]:
            return result(reason="conflicting_option_and_action")
        return result(matches[0], method="candidate_text")
    if re.search(r"\[[^\]]+\]", clean):
        return result(reason="action_not_available")
    if index is not None and not clean[option.end():].strip():
        return result(actions[index], method="option")
    return result(reason="no_legal_action")


def parse_oracle(text, id_name_dict, graph=None):
    clean = plain_text(text)
    matches = list(re.finditer(r"Hello\s*<([^<>]+)>\s*\(\s*(\d+)\s*\)\s*:\s*(\S[\s\S]*)", clean, re.I))
    headers = re.findall(r"Hello\s*<[^<>]+>\s*\(\s*\d+\s*\)\s*:", clean, re.I)
    if len(matches) != 1 or len(headers) != 1:
        return {"status": "rejected", "reason": "invalid_or_ambiguous_oracle_instruction"}
    match = matches[0]
    real_id = int(match.group(2))
    found = [(idx, name) for idx, (name, rid) in id_name_dict.items() if rid == real_id]
    if len(found) != 1:
        return {"status": "rejected", "reason": "unknown_robot_id"}
    idx, name = found[0]
    if canonical(name) != canonical(match.group(1)):
        return {"status": "rejected", "reason": "robot_class_id_mismatch"}
    references = validate_references(match.group(3), graph) if graph is not None else {"status": "not_evaluated"}
    if references['status'] == 'rejected':
        return {"status": "rejected", "reason": references['reason'], "reference_validation": references,
                "agent_index": idx, "agent_id": real_id, "class_name": name}
    return {"status": "accepted", "reason": None, "agent_index": idx,
            "agent_id": real_id, "class_name": name, "instruction": match.group(3),
            "reference_validation": references}


def run_robot_turn(llm, agent_node, chat_info, available_plans, actions):
    """Keep raw evidence and the original three stages; return compact feedback."""
    info = {"num_available_actions": len(actions), "action_list": actions,
            "plan": None, "prompts": [], "raw_outputs": {}, "parse": None,
            "generation": {}, "failure_category": None, "failure_reason": None,
            "failure_root": None}
    recorder = getattr(llm.args, 'recorder', None)
    prompt = Path(chat_info["prompt_path"]).read_text(encoding="utf-8")
    for key, value in (("#OBSERVATION#", chat_info["observation"]),
                       ("#ACTIONLIST#", available_plans), ("#INSTRUCTION#", chat_info["instruction"])):
        prompt = prompt.replace(key, value)

    def generate(stage, messages):
        info["prompts"].append({"stage": stage, "messages": messages})
        try:
            output, metadata = generate_text(llm, stage, messages)
        except GenerationRejected as exc:
            info["raw_outputs"][stage] = exc.raw_output
            info["generation"][stage] = exc.metadata
            llm.write_log_to_file(f"{stage}: {exc.raw_output}")
            raise
        info["raw_outputs"][stage] = output
        info["generation"][stage] = metadata
        llm.write_log_to_file(f"{stage}: {output}")
        return output

    def reject(root, model_text=None):
        # A selected action is retained as evidence, but not dispatched after a failed stage.
        info["selected_action"] = info["plan"]
        info.update(plan=None, failure_category=root['category'], failure_reason=root['reason'], failure_root=root)
        message = failure_feedback(root, agent_node['id'], model_text)
        info.update(outputs=message, cost=llm.total_cost)
        return message, info

    def decline(text, stage):
        root = assess_decline(chat_info['instruction'], chat_info.get('state_graph'), agent_node['id'], actions)
        root['stage'] = stage
        info['model_refusal'] = text  # Full reason retained as model testimony, not ground truth.
        return reject(root, text)

    try:
        first = generate("agent_reasoning", [{"role": "user", "content": prompt}])
        parsed_capability = parse_capability(first)
        status = parsed_capability['status']
        info.update(capability=status, capability_parse=parsed_capability)
        if recorder:
            recorder.event('capability_result', agent_id=agent_node['id'], status=status,
                           raw_output=first, available_actions=actions, result=parsed_capability)
        if status == 'no':
            info['parse'] = {'status': 'not_attempted', 'reason': 'agent_declined'}
            return decline(first, 'agent_reasoning')
        if status != 'yes':
            info['parse'] = {'status': 'not_attempted', 'reason': parsed_capability['reason']}
            return reject(failure('output_format_error', parsed_capability['reason'], 'agent_reasoning', parsed_capability))
        messages = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": first},
                    {"role": "user", "content": "Answer with only one best next action in the list of available actions. So the answer is"}]
        selected = generate("agent_selection", messages)
        try:
            parsed = parse_action(actions, selected)
        except Exception as exc:
            raise ProtocolParseError('Action parser raised an exception') from exc
        info['parse'] = parsed
        info['plan'] = parsed['action']
        if recorder:
            recorder.event('action_parse_result', agent_id=agent_node['id'], raw_output=selected,
                           available_actions=actions, result=parsed)
        if parsed['reason'] == 'agent_declined':
            return decline(selected, 'agent_selection')
        if not parsed['action']:
            return reject(failure('action_invalid', parsed['reason'], 'agent_selection', parsed))
        judge = Path(llm.args.judge_prompt_path).read_text(encoding="utf-8")
        judge = judge.replace("#INSTRUCTION#", chat_info["instruction"]).replace("#PLAN#", info['plan'])
        judge = judge.replace("#AGENT#", f"<{agent_node['class_name']}>")
        info["judge_is_execution_evidence"] = False
        generate("agent_judge", [{"role": "user", "content": judge}])
        message = f"Robot({agent_node['id']}): SELECTED {info['plan']}; execution pending."
        info.update(outputs=message, cost=llm.total_cost)
        return message, info
    except GenerationRejected as exc:
        if info['parse'] is None:
            info['parse'] = {'status': 'not_attempted', 'reason': exc.root['reason']}
        return reject(exc.root)
