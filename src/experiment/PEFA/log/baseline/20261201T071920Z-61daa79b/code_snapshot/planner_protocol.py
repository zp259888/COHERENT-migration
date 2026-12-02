"""Shared, deterministic output parsing. No model calls or guessed actions."""

import re
from pathlib import Path

PARSER_VERSION = "coherent-protocol-1"


class ProtocolParseError(RuntimeError):
    """Unexpected parser implementation failure, distinct from rejected input."""


def plain_text(text):
    """Remove presentation markup without changing object names/IDs."""
    text = text if isinstance(text, str) else ""
    text = re.sub(r"^\s*```[^\n]*\n|\n\s*```\s*$", "", text.strip())
    text = re.sub(r"\*\*|__|`", "", text)
    return re.sub(r"^\s*(?:>\s*|#{1,6}\s+)", "", text).strip()


def capability(text):
    text = plain_text(text)
    if re.match(r"YES\s+I\s+CAN\b", text, re.I):
        return "yes"
    if re.match(r"SORRY\s*,?\s*I\s+CANNOT\b", text, re.I):
        return "no"
    return "unknown"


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
    if capability(clean) == "no":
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


def parse_oracle(text, id_name_dict):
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
    return {"status": "accepted", "reason": None, "agent_index": idx,
            "agent_id": real_id, "class_name": name, "instruction": match.group(3)}


def run_robot_turn(llm, agent_node, chat_info, available_plans, actions):
    """PEFA / PEFA_wo_history share the same capability and action protocol.

    Keep the original reason -> select -> judge sequence. The judge remains a
    model statement, never evidence that a physical skill has succeeded.
    """
    info = {"num_available_actions": len(actions), "action_list": actions,
            "plan": None, "prompts": [], "raw_outputs": {}, "parse": None,
            "failure_category": None, "failure_reason": None}
    prompt = Path(chat_info["prompt_path"]).read_text(encoding="utf-8")
    for key, value in (("#OBSERVATION#", chat_info["observation"]),
                       ("#ACTIONLIST#", available_plans), ("#INSTRUCTION#", chat_info["instruction"])):
        prompt = prompt.replace(key, value)

    def generate(stage, messages):
        llm.request_stage = stage
        info["prompts"].append({"stage": stage, "messages": messages})
        outputs, usage = llm.generator(messages, llm.sampling_params)
        llm.total_cost += usage
        output = outputs[0] if outputs and isinstance(outputs[0], str) else ""
        info["raw_outputs"][stage] = output
        llm.write_log_to_file(f"{stage}: {output}")
        return output

    first = generate("agent_reasoning", [{"role": "user", "content": prompt}])
    status = capability(first)
    info["capability"] = status
    recorder = getattr(llm.args, 'recorder', None)
    if recorder:
        recorder.event('capability_result', agent_id=agent_node['id'], status=status,
                       raw_output=first, available_actions=actions)
    reason = None
    if status == "yes":
        messages = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": first},
                    {"role": "user", "content": "Answer with only one best next action in the list of available actions. So the answer is"}]
        selected = generate("agent_selection", messages)
        try:
            parsed = parse_action(actions, selected)
        except Exception as exc:
            raise ProtocolParseError('Action parser raised an exception') from exc
        info["parse"] = parsed
        info["plan"] = parsed["action"]
        reason = parsed["reason"]
        if recorder:
            recorder.event('action_parse_result', agent_id=agent_node['id'],
                           raw_output=selected, available_actions=actions, result=parsed)
    else:
        reason = "agent_declined" if status == "no" else "invalid_capability_prefix"
        info["parse"] = {"status": "not_attempted", "reason": reason}
    if info["plan"] is None:
        info["failure_category"] = "model_output_invalid"
        info["failure_reason"] = reason
        message = f"No action executed: {reason}. Available actions: {available_plans}"
    else:
        plan = info["plan"]
        message = f" The action I finally decided to perform is {plan}. "
        judge = Path(llm.args.judge_prompt_path).read_text(encoding="utf-8")
        judge = judge.replace("#INSTRUCTION#", chat_info["instruction"]).replace("#PLAN#", plan)
        judge = judge.replace("#AGENT#", f"<{agent_node['class_name']}>")
        info["judge_is_execution_evidence"] = False
        message += generate("agent_judge", [{"role": "user", "content": judge}])
    info.update(outputs=message, cost=llm.total_cost)
    return message, info
