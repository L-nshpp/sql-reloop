"""Small, capped cost for excess explanation tokens per compare decision.

Counts come from the rollout tokenizer, excluding tool JSON/SQL and tool results.
Splitting explanation into several tool-free turns does not reset the allowance.
"""

INITIAL_ALLOWANCE = 2048
FOLLOWUP_ALLOWANCE = 1024
COST_PER_1024 = 0.02
MAX_COST = 0.10


def length_fields(workflow):
    events = (workflow or {}).get("reasoning_token_events")
    fields = dict(
        reasoning_length_penalty=0.0,
        reasoning_length_measured=False,
        reasoning_tokens=0,
        reasoning_excess_tokens=0,
    )
    if events is None:
        return fields  # Legacy audit records lack trustworthy token counts.
    assistants = [m for m in workflow.get("messages", []) if m.get("role") == "assistant"]
    if len(events) != len(assistants):
        raise ValueError("Explanation token audit must cover every assistant turn")
    totals = {}
    decision = 0
    for turn, (event, message) in enumerate(zip(events, assistants), 1):
        tokens = event.get("content_tokens")
        if event.get("assistant_turn") != turn or type(tokens) is not int or tokens < 0:
            raise ValueError("Invalid controller explanation token audit")
        totals[decision] = totals.get(decision, 0) + tokens
        if any(c.get("function", {}).get("name") == "compare_sql" for c in message.get("tool_calls", [])):
            decision += 1
    excess = sum(
        max(0, count - (INITIAL_ALLOWANCE if i == 0 else FOLLOWUP_ALLOWANCE)) for i, count in totals.items()
    )
    return dict(
        reasoning_length_penalty=-min(MAX_COST, COST_PER_1024 * excess / 1024),
        reasoning_length_measured=True,
        reasoning_tokens=sum(totals.values()),
        reasoning_excess_tokens=excess,
    )
