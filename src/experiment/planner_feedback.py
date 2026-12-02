"""Evidence-based diagnostics shared by planning, logging and offline replay."""

import re

FEEDBACK_VERSION = "coherent-feedback-3"


def failure(category, reason, stage, evidence=None):
    return {"category": category, "reason": reason, "stage": stage,
            "evidence": evidence or {}}


def generation_failure(text, metadata, stage):
    """A length-limited response is rejected even when a partial action exists."""
    metadata = metadata or {}
    finishes = metadata.get("finish_reasons", [])
    evidence = {key: metadata[key] for key in
                ("call_id", "response_id", "finish_reasons", "usage", "max_tokens") if key in metadata}
    evidence["visible_characters"] = len(text) if isinstance(text, str) else 0
    if "length" in finishes:
        return failure("generation_error", "output_truncated", stage, evidence)
    if any(value not in (None, "stop") for value in finishes):
        return failure("generation_error", "unsupported_finish_reason", stage, evidence)
    if not isinstance(text, str) or not text.strip():
        return failure("generation_error", "empty_output", stage, evidence)
    return None


class GenerationRejected(Exception):
    def __init__(self, root, raw_output, metadata):
        super().__init__(root["reason"])
        self.root, self.raw_output, self.metadata = root, raw_output, metadata


def generate_text(owner, stage, messages):
    owner.request_stage = stage
    # A mock/legacy generator cannot accidentally inherit a previous response's metadata.
    owner.last_generation = None
    # 每次复制参数，避免规划阶段的大预算泄漏到后续的动作选择/Judge 调用。
    params = dict(owner.sampling_params)
    budget_key = ('reasoning_max_tokens' if stage in ('oracle_reasoning', 'agent_reasoning')
                  else 'judge_max_tokens' if stage == 'agent_judge' else None)
    budget = getattr(getattr(owner, 'args', None), budget_key, None) if budget_key else None
    if budget is not None:
        params['max_tokens'] = budget
    outputs, cost = owner.generator(messages, params)
    owner.total_cost += cost
    output = outputs[0] if outputs and isinstance(outputs[0], str) else ""
    metadata = owner.last_generation or {}
    root = generation_failure(output, metadata, stage)
    if root:
        raise GenerationRejected(root, output, metadata)
    return output, metadata


def normalized_name(value):
    return " ".join(value.replace("_", " ").lower().split())


def validate_references(text, graph):
    """Check explicitly named references; never correct IDs or invent objects.

    This is reference validation, not natural-language instruction acceptance.
    """
    refs = []
    nodes = {n["id"]: n for n in graph["nodes"]}
    tags = list(re.finditer(r"<([^<>]+)>", text))
    if text.count("<") != len(tags) or text.count(">") != len(tags):
        return {"status": "rejected", "reason": "malformed_object_reference", "references": refs}
    for tag in tags:
        suffix = re.match(r"\s*\(\s*(\d+)\s*\)", text[tag.end():])
        if not suffix:
            return {"status": "rejected", "reason": "missing_or_invalid_object_id",
                    "reference": tag.group(0), "references": refs}
        node_id, supplied = int(suffix.group(1)), tag.group(1)
        ref = {"id": node_id, "supplied_name": supplied}
        refs.append(ref)
        if node_id not in nodes:
            return {"status": "rejected", "reason": "unknown_object_id", "references": refs}
        ref["expected_name"] = nodes[node_id]["class_name"]
        if normalized_name(supplied) != normalized_name(ref["expected_name"]):
            return {"status": "rejected", "reason": "object_name_id_mismatch", "references": refs}
    return {"status": "accepted", "reason": None, "references": refs,
            "scope": "explicit_name_id_pairs_only"}


def assess_decline(instruction, graph, agent_id, actions):
    """Conservatively verify the observed arm/basket handoff precondition.

    Other refusals stay neutral. A model's explanation alone is never a label.
    Only a single positive placement instruction with two explicit references
    qualifies for this rule. It uses the selected robot's symbolic observation.
    """
    neutral = failure("agent_declined", "agent_declined", "agent_reasoning",
                      {"precondition_assessment": "not_verified"})
    if not graph:
        return neutral
    body = instruction.split(":", 1)[-1]
    if re.search(r"\b(?:not|don't|never|if|unless|then)\b", body, re.I):
        return neutral
    verbs = re.findall(r"\[([^\]]+)\]", body)
    verbs = [normalized_name(v) for v in verbs if normalized_name(v) not in ("in", "into")]
    placement = (len(verbs) == 1 and verbs[0] in ("place", "putinto", "putin"))
    if not verbs:
        placement = bool(re.match(r"\s*(?:please\s+)?(?:place|put)\b", body, re.I)
                         and re.search(r"\b(?:in|into)\b", body, re.I))
    refs = re.findall(r"<([^<>]+)>\s*\(\s*(\d+)\s*\)", body)
    if not placement or len(refs) != 2 or validate_references(body, graph)["status"] != "accepted":
        return neutral
    nodes = {n["id"]: n for n in graph["nodes"]}
    if agent_id not in nodes or normalized_name(nodes[agent_id]["class_name"]) != "robot arm":
        return neutral
    item, basket = (int(r[1]) for r in refs)
    def edge(a, relation, b):
        return any(e["from_id"] == a and e["to_id"] == b and e["relation_type"] == relation
                   for e in graph["edges"])
    if normalized_name(nodes[basket]["class_name"]) != "basket" or not edge(agent_id, "HOLD", item):
        return neutral
    carriers = [n for n in graph["nodes"] if n["class_name"] == "quadrotor" and edge(n["id"], "WITH", basket)]
    surfaces = [e["to_id"] for e in graph["edges"] if e["from_id"] == agent_id and e["relation_type"] == "ON"]
    if len(carriers) != 1 or len(surfaces) != 1:
        return neutral
    carrier, surface = carriers[0], surfaces[0]
    expected = f"[putinto] <{nodes[item]['class_name']}>({item}) into <{nodes[basket]['class_name']}>({basket})"
    if expected in actions:
        return neutral
    if "FLYING" in carrier["states"] and edge(carrier["id"], "ABOVE", surface) and not edge(carrier["id"], "ON", surface):
        return failure("precondition_unmet", "carrier_not_landed", "agent_reasoning", {
            "source": "selected_agent_symbolic_observation", "rule": "arm_basket_handoff_v1",
            "carrier_id": carrier["id"], "carrier_state": carrier["states"],
            "surface_id": surface, "basket_id": basket, "held_object_id": item,
            "required_action_absent": expected,
            "hint": f"Quadrotor({carrier['id']}) must land on surface({surface}) before loading basket({basket})."})
    return neutral


def refusal_excerpt(text, limit=220):
    """A compact, explicitly unverified model explanation; full text stays raw."""
    lines = [re.sub(r"\s+", " ", line).strip(" *#\t") for line in text.splitlines()]
    lines = [line for line in lines if line and not re.fullmatch(r"SORRY[,]? I CANNOT[.!]?", line, re.I)]
    useful = [line for line in lines if re.search(r"\b(?:because|since|need|cannot|can't|unable|obstacle)\b", line, re.I)]
    chosen = (useful or lines or [""])[0]
    return chosen if len(chosen) <= limit else chosen[:limit - 3] + "..."


def failure_feedback(root, agent_id=None, model_text=None):
    who = f"Robot({agent_id})" if agent_id is not None else "Planner"
    reason, evidence = root["reason"], root.get("evidence", {})
    hint = evidence.get("hint", "")
    if not hint and reason == "agent_declined":
        excerpt = refusal_excerpt(model_text or "")
        hint = f"Model explanation (unverified): {excerpt}" if excerpt else "Refusal reason not verified."
    if not hint and reason == "object_name_id_mismatch":
        ref = evidence["references"][-1]
        hint = f"ID {ref['id']} is {ref['expected_name']}, not {ref['supplied_name']}. Recheck the observation."
    if not hint and reason == "output_truncated":
        hint = "Incomplete response; no downstream extraction or execution."
    return f"{who}: NOT_EXECUTED; {root['stage']}/{reason}. {hint}".strip()


def compact_feedback(event):
    """Small research record linked to the complete round evidence."""
    root = event.get("failure_root")
    execution = event["execution"]["status"]
    status = "executed" if execution == "returned" else "not_executed"
    if root:
        status = "blocked" if root["category"] in ("agent_declined", "precondition_unmet") else "rejected"
        if execution in ("returned", "raised_exception") or root["category"] in ("api_error", "program_error", "parse_error"):
            status = "error"
    return {"decision_id": event["decision_id"], "round": event["round"],
            "robot_id": event["agent_id"], "action": event["action"], "status": status,
            "failure": {k: root[k] for k in ("category", "reason", "stage")} if root else None,
            # 非阻塞诊断单独记录；不能把 Judge 不可用计为一次动作执行失败。
            "warnings": [{k: warning[k] for k in ('category', 'reason', 'stage')}
                         for warning in event.get('warnings', [])],
            "format_recovered": bool(((event.get('agent_info') or {}).get('parse') or {}).get('format_recovered')),
            "judge_status": (event.get('agent_info') or {}).get('judge_status', 'not_attempted'),
            "execution_status": execution,
            "action_validation": event["subtask_validation"]["status"],
            "instruction_validation": "not_evaluated", "physical_execution": "not_observed",
            "task_complete": event["task_complete"], "message": event["agent_message"]}
