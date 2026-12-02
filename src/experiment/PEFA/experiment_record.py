"""Append-only experiment evidence; explicit schema and no API credentials."""

import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

SCHEMA_VERSION = 3


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class Recorder:
    def __init__(self, directory, secret="", context=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.secret = secret
        self.context = dict(context or {})
        path = self.directory / 'events.jsonl'
        self.event_count = len(path.read_text(encoding='utf-8').splitlines()) if path.exists() else 0

    def clean(self, value):
        if isinstance(value, dict):
            return {str(k): self.clean(v) for k, v in value.items()
                    if str(k).lower() not in {"api_key", "authorization", "secret", "access_token"}}
        if isinstance(value, (tuple, list)):
            return [self.clean(v) for v in value]
        if isinstance(value, str) and self.secret:
            return value.replace(self.secret, "[REDACTED]")
        return value

    def write_json(self, name, value):
        target = self.directory / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(self.clean(value), ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)

    def event(self, kind, **fields):
        record = dict(schema_version=SCHEMA_VERSION, timestamp=utc_now(),
                      **self.context, event=kind, **fields)
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(self.clean(record), ensure_ascii=False) + "\n")
        self.event_count += 1
        return self.event_count

    def feedback(self, fields, evidence_line):
        record = dict(schema_version=SCHEMA_VERSION, run_id=self.context.get('run_id'),
                      attempt_id=self.context.get('attempt_id'), task_id=self.context.get('task_id'),
                      env=self.context.get('env'), repetition=self.context.get('repetition'), **fields,
                      evidence_ref={'file': 'events.jsonl', 'line': evidence_line})
        record = self.clean(record)
        with (self.directory / 'feedback.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        with (self.directory / 'feedback.txt').open('a', encoding='utf-8') as handle:
            handle.write(f"Round {record['round']:02d} | {record['status']} | {record['message']}\n")


def start_run(args, data_path, parser_version):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    directory = Path(args.log_dir).resolve() / run_id
    recorder = Recorder(directory, args.api_key, {"run_id": run_id})
    experiment_root = Path(__file__).resolve().parent.parent
    code = {}
    # Archive the actual local Python files, including uncommitted edits.
    for method in ("PEFA", "PEFA_wo_history", "CRMS", "DRMS"):
        for source in sorted((experiment_root / method).rglob("*.py")):
            if any(p in {"__pycache__", "log", "logs", "code_snapshot"} for p in source.parts) or directory in source.parents:
                continue
            relative = source.relative_to(experiment_root)
            target = directory / "code_snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            content = source.read_bytes()
            target.write_bytes(content)
            code[relative.as_posix()] = sha256(content)
    for shared in sorted(experiment_root.glob('planner_*.py')):
        (directory / "code_snapshot" / shared.name).write_bytes(shared.read_bytes())
        code[shared.name] = sha256(shared.read_bytes())
    try:
        # A surrounding workspace's Git history is not this archive's history.
        if not (experiment_root.parents[1] / '.git').exists():
            raise OSError('This source tree has no Git metadata')
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=experiment_root,
                                capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    prompts = {}
    prompt_dir = directory / "prompts"
    prompt_dir.mkdir()
    for name in ("oracle", "quadrotor", "robot_dog", "robot_arm", "judge"):
        key = name + "_prompt_path"
        original = Path(getattr(args, key)).resolve()
        content = original.read_bytes()
        frozen = prompt_dir / (name + ".txt")
        frozen.write_bytes(content)
        prompts[name] = {"original_path": str(original), "sha256": sha256(content),
                         "snapshot": frozen.relative_to(directory).as_posix()}
        setattr(args, key, str(frozen))
    packages = {}
    for name in ("openai", "httpx", "backoff", "numpy", "PyYAML", "tqdm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    endpoint = urlsplit(args.base_url)
    endpoint = urlunsplit((endpoint.scheme, endpoint.netloc.split("@")[-1], endpoint.path, "", ""))
    data_bytes = Path(data_path).read_bytes()
    (directory / "environment.json").write_bytes(data_bytes)
    metadata = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "created_at": utc_now(),
        "storage_mode": args.storage_mode,
        "method": "PEFA", "backend": "symbolic_graph", "physical_execution_observed": False,
        "config_name": args.config_name, "source": args.source, "model_id": args.lm_id,
        "base_url": endpoint, "generation": {"temperature": args.t, "top_p": args.top_p,
        "max_tokens": args.max_tokens, "n": args.n,
        "reasoning_effort": args.reasoning_effort,
        "stage_max_tokens": {
            "oracle_reasoning": args.reasoning_max_tokens or args.max_tokens,
            "oracle_extraction": args.max_tokens,
            "agent_reasoning": args.reasoning_max_tokens or args.max_tokens,
            "agent_selection": args.max_tokens,
            "agent_judge": args.judge_max_tokens or args.max_tokens}}, "repeat": args.repeat,
        "env": args.env, "tasks": args.task, "environment_sha256": sha256(data_bytes),
        "prompts": prompts, "parser_version": parser_version, "git_commit": commit,
        "code_files": code, "code_sha256": sha256(json.dumps(code, sort_keys=True).encode()),
        "python": platform.python_version(), "platform": platform.platform(), "packages": packages,
        "round_budget_policy": "legacy: success requires rounds <= 2*GT; stop after 2*GT+1 rounds",
        "billing_cost": None, "billing_note": "Unknown; legacy numeric cost is not a GLM price estimate.",
        "request_policy": {"system_prompt": "You are a helper assistant.", "timeout_seconds": args.api_timeout,
                           "max_attempts": 3, "sdk_retries": 0},
        "feedback_version": "coherent-feedback-3",
        "protocol_policy": {"reject_truncated_response": True, "reject_empty_response": True,
                            "capability_declaration_position": "explicit_line_or_sentence",
                            "validate_explicit_object_references": True,
                            "refusal_classification": "neutral_unless_symbolic_rule_verified",
                            "judge_policy": args.judge_policy,
                            "judge_is_execution_evidence": False,
                            "action_matching": "whole_candidate_with_presentation_normalization",
                            "history_feedback": "compact_with_raw_evidence_reference"},
    }
    recorder.write_json("metadata.json", metadata)
    return recorder


def goal_progress(graph, goal):
    """All predicates, including those after the first unsatisfied predicate."""
    result = {}
    for name, value in goal.items():
        ids = [int(v) for v in re.findall(r"\((\d+)\)", name)]
        if len(ids) != 2:
            result[name] = {"status": "unknown"}
            continue
        relation = name.split("_", 1)[0].upper()
        observed = sum(e["from_id"] == ids[0] and e["to_id"] == ids[1]
                       and e["relation_type"] == relation for e in graph["edges"])
        result[name] = {"required": value[0], "observed": observed,
                        "status": "satisfied" if observed == value[0] else "pending"}
    return result


def validate_action_effect(graph, agent_id, action):
    """Validate an atomic symbolic action, not arbitrary Oracle language or RGB."""
    ids = [int(v) for v in re.findall(r"\((\d+)\)", action)]
    names = re.findall(r"\[([^\]]+)\]", action)
    evidence = {"scope": "selected_action_symbolic_effect", "status": "not_evaluated",
                "instruction_acceptance": "not_evaluated", "physical_execution": "not_observed"}
    if not names or not ids:
        return evidence
    verb = names[0]
    nodes = {n["id"]: n for n in graph["nodes"]}
    def edge(a, b, relation):
        return any(e["from_id"] == a and e["to_id"] == b and e["relation_type"] == relation
                   for e in graph["edges"])
    target = ids[0]
    passed = None
    if verb in ("open", "close"):
        state = "OPEN" if verb == "open" else "CLOSED"
        passed = state in nodes[target]["states"]
    elif verb == "grab":
        passed = edge(agent_id, target, "HOLD")
    elif verb in ("putinto", "puton") and len(ids) == 2:
        passed = edge(target, ids[1], "INSIDE" if verb == "putinto" else "ON") and not edge(agent_id, target, "HOLD")
    elif verb in ("land_on", "takeoff_from"):
        passed = ("LAND" if verb == "land_on" else "FLYING") in nodes[agent_id]["states"]
        passed = passed and edge(agent_id, target, "ON" if verb == "land_on" else "ABOVE")
    elif verb == "movetowards":
        if nodes[target]["category"] == "Rooms":
            passed = edge(agent_id, target, "INSIDE")
        else:
            relation = "ABOVE" if nodes[agent_id]["class_name"] == "quadrotor" else "CLOSE"
            passed = edge(agent_id, target, relation)
    evidence.update(status="not_evaluated" if passed is None else ("passed" if passed else "failed"),
                    action=action)
    return evidence


def summarize(attempts):
    failures = Counter()
    reasons, stages, warnings = Counter(), Counter(), Counter()
    for result in attempts:
        failures.update(result.get("failure_counts", {}))
        reasons.update(result.get('failure_reason_counts', {}))
        stages.update(result.get('failure_stage_counts', {}))
        warnings.update(result.get('warning_counts', {}))
    successful = [a for a in attempts if a['success']]
    return {"attempts": len(attempts), "successes": len(successful),
            "success_rate": sum(a["success"] for a in attempts) / len(attempts) if attempts else None,
            "rounds": sum(a["rounds"] for a in attempts),
            "executed_actions": sum(a["executed_actions"] for a in attempts),
            "mean_rounds_all_attempts": sum(a['rounds'] for a in attempts) / len(attempts) if attempts else None,
            "mean_actions_successful_attempts": sum(a['executed_actions'] for a in successful) / len(successful) if successful else None,
            "failure_counts": dict(failures), "failure_reason_counts": dict(reasons),
            "failure_stage_counts": dict(stages), "warning_counts": dict(warnings),
            "format_recoveries": sum(a.get('format_recoveries', 0) for a in attempts), "results": attempts}
