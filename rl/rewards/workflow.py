"""Workflow rewards and repetition penalties."""

import re

from ..contracts import validate_arguments
from ..tool_parser import load_json

FAILURES = {"MISMATCH", "INVALID_CANDIDATE"}
COMPARE_STATUSES = FAILURES | {"PASS", "UNKNOWN"}


REPEAT_INFO_COST = 0.02
REPEAT_COMPARE_COST = 0.03
POST_PASS_COMPARE_COST = 0.05
POST_PASS_IDLE_COST = 0.01
SELF_COMPARE_COST = 0.05
REPEATED_REJECTED_SUBMIT_COST = 0.03
SUBMIT_REJECTIONS = {"MISSING_CHECKS", "REJECTED_CANDIDATE", "EXPLORATION_REQUIRED"}
MAX_REPETITION_COST = 0.20


def _candidate_identity(sql):
    """Identify cosmetic SQL variants for rewards; never change executed SQL."""
    try:
        import sqlglot
        from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

        trees = [
            t
            for t in sqlglot.parse(sql, read="postgres")
            if t is not None and not isinstance(t, sqlglot.exp.Semicolon)
        ]
        if len(trees) != 1 or trees[0] is None:
            return ("raw", sql.strip())
        tree = normalize_identifiers(trees[0], dialect="postgres")
        for node in tree.walk():
            node.comments = None
        return ("ast", tree.sql(dialect="postgres"))
    except Exception:
        return ("raw", sql.strip())


def repetition_penalties(events, base_sql=None):
    penalties = dict(
        repeated_info_penalty=0.0,
        repeated_compare_penalty=0.0,
        post_pass_compare_penalty=0.0,
        post_pass_idle_penalty=0.0,
        self_compare_penalty=0.0,
        repeated_rejected_submit_penalty=0.0,
    )
    base_identity = _candidate_identity(base_sql) if base_sql else None
    remaining = MAX_REPETITION_COST
    info_seen, passed = False, False
    known_candidates = set()
    rejected_submissions = set()
    for event in events:
        response = event["response"]
        key, cost = None, 0.0
        if event["name"] == "__no_tool_turn__":
            if passed:
                key, cost = "post_pass_idle_penalty", POST_PASS_IDLE_COST
        elif not response or response.get("error"):
            continue
        elif event["name"] == "get_base_sql_info" and "tables" in response and "plan" in response:
            if info_seen:
                key, cost = "repeated_info_penalty", REPEAT_INFO_COST
            info_seen = True
        elif event["name"] == "compare_sql" and response.get("status") in COMPARE_STATUSES:
            identity = _candidate_identity(event["args"]["sql"])
            # One action incurs only one penalty, even if both conditions hold.
            is_base = base_identity is not None and identity == base_identity
            if is_base:
                key, cost = "self_compare_penalty", SELF_COMPARE_COST
            elif passed:
                key, cost = "post_pass_compare_penalty", POST_PASS_COMPARE_COST
            elif identity in known_candidates:
                key, cost = "repeated_compare_penalty", REPEAT_COMPARE_COST
            # UNKNOWN is not a definite verdict; allow retries without treating
            # an otherwise novel candidate as a known failed SQL.
            if response["status"] != "UNKNOWN":
                known_candidates.add(identity)
            if response["status"] == "PASS" and not is_base:
                # A fresh successful check permits a new submission attempt.
                rejected_submissions.discard(identity)
            passed = passed or (response["status"] == "PASS" and not is_base)
        elif (
            event["name"] == "submit_sql"
            and response.get("submitted") is False
            and response.get("status") in SUBMIT_REJECTIONS
        ):
            identity = _candidate_identity(event["args"]["sql"])
            if identity in rejected_submissions:
                key, cost = "repeated_rejected_submit_penalty", REPEATED_REJECTED_SUBMIT_COST
            rejected_submissions.add(identity)
        if key:
            charged = min(cost, remaining)
            penalties[key] -= charged
            remaining = max(0.0, remaining - charged)
    return penalties


def workflow_components(workflow, candidate_sql, *, success):
    """All rewards are episode-level milestones, not sums over repeated calls.

    Only a terminally correct non-base submission unlocks the resolution and
    immediate-submit bonuses. Parser metadata must come from the agent loop.
    """
    components = dict(
        format_reward=0.0,
        tool_reward=0.0,
        immediate_submit_reward=0.0,
        first_pass_reward=0.0,
        repair_reward=0.0,
        repeated_info_penalty=0.0,
        repeated_compare_penalty=0.0,
        post_pass_compare_penalty=0.0,
        post_pass_idle_penalty=0.0,
        self_compare_penalty=0.0,
        repeated_rejected_submit_penalty=0.0,
    )
    if not workflow:
        return components
    # Prefer the controller-owned task field; old records retain it in initial user prompt.
    base_sql = workflow.get("base_sql")
    if not base_sql:
        for message in workflow.get("messages", []):
            if message.get("role") == "assistant":
                break
            if message.get("role") == "user":
                match = re.search(r"## Base SQL\s*```sql\n(.*?)\n```", message.get("content", ""), re.S)
                if match:
                    base_sql = match[1]
                    break
    base_identity = _candidate_identity(base_sql) if base_sql else None
    parser = workflow.get("parser_events") or []
    parser_by_turn = {event.get("assistant_turn"): event for event in parser}
    events, calls, turns = [], {}, 0
    for message in workflow.get("messages", []):
        if message.get("role") == "assistant":
            turns += 1
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                audit = parser_by_turn.get(turns, {})
                # Only completed, genuinely tool-free turns. A malformed or
                # truncated attempted call is not a reasoning-length penalty.
                if audit.get("format") == "no_call" and not audit.get("error"):
                    events.append(dict(turn=turns, name="__no_tool_turn__", args={}, response=None))
                continue
            if len(tool_calls) != 1:
                continue
            call = tool_calls[0]
            try:
                fn = call["function"]
                args = fn["arguments"]
                args = load_json(args) if isinstance(args, str) else args
                validate_arguments(fn["name"], args)
                event = dict(turn=turns, name=fn["name"], args=args, response=None)
                calls[call["id"]] = event
                events.append(event)
            except (KeyError, ValueError, TypeError):
                continue
        elif message.get("role") == "tool" and message.get("tool_call_id") in calls:
            try:
                response = load_json(message.get("content", ""))
                if isinstance(response, dict):
                    calls[message["tool_call_id"]]["response"] = response
            except (ValueError, TypeError):
                pass
    components.update(repetition_penalties(events, base_sql))
    # A missing/no-call/invalid turn cannot be diluted by more valid calls.
    if (
        turns
        and len(parser) == turns
        and [p.get("assistant_turn") for p in parser] == list(range(1, turns + 1))
    ):
        formats = {p.get("format") for p in parser}
        if formats == {"strict"}:
            components["format_reward"] = 0.01
        elif formats <= {"strict", "control_char_recovery"}:
            components["format_reward"] = 0.005
    checks = []
    for event in events:
        response = event["response"]
        if not response or response.get("error"):
            continue
        if event["name"] == "get_base_sql_info" and "tables" in response and "plan" in response:
            components["tool_reward"] = max(components["tool_reward"], 0.004)
        elif event["name"] == "compare_sql" and response.get("status") in COMPARE_STATUSES:
            if base_identity is None or _candidate_identity(event["args"]["sql"]) != base_identity:
                checks.append(event)
    if checks:
        components["tool_reward"] += 0.006
    # No reward for recovering just the JSON, UNKNOWN, cached failures or
    # submitting another SQL than the checked and terminally verified one.
    if not success:
        return components
    candidate_identity = _candidate_identity(candidate_sql) if candidate_sql else None
    first_pass = next((e for e in checks if e["response"]["status"] == "PASS"), None)
    accepted = next(
        (
            e
            for e in events
            if e["name"] == "submit_sql"
            and _candidate_identity(e["args"]["sql"]) == candidate_identity
            and e["response"]
            and e["response"].get("submitted") is True
            and e["response"].get("return_base") is False
        ),
        None,
    )
    if not accepted:
        return components
    candidate_passes = [
        e
        for e in checks
        if e["turn"] < accepted["turn"]
        and e["response"]["status"] == "PASS"
        and _candidate_identity(e["args"]["sql"]) == candidate_identity
    ]
    if candidate_passes and accepted["turn"] == candidate_passes[-1]["turn"] + 1:
        components["immediate_submit_reward"] = 0.05
    # Keep the existing first-success / repair milestones. A previous PASS for
    # another candidate must not cancel the independent timely-submit credit.
    if not first_pass or _candidate_identity(first_pass["args"]["sql"]) != candidate_identity:
        return components
    if first_pass is checks[0]:
        components["first_pass_reward"] = 0.03
    elif any(
        e["turn"] < first_pass["turn"]
        and e["response"]["status"] in FAILURES
        and _candidate_identity(e["args"]["sql"]) != candidate_identity
        for e in checks
    ):
        components["repair_reward"] = 0.02
    return components
