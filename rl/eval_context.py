"""Context-window budgeting for SQL evaluation."""

from __future__ import annotations

import contextvars
import copy
import hashlib
import json
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ContextPolicy:
    context_window: int = 40960
    safety_tokens: int = 512
    output_budgets: tuple[int, ...] = (8192, 4096, 2048)
    version: str = "sql_eval_context_v1"

    def __post_init__(self):
        if (
            not self.output_budgets
            or any(type(n) is not int or n <= 0 for n in self.output_budgets)
            or tuple(sorted(set(self.output_budgets), reverse=True)) != self.output_budgets
            or type(self.context_window) is not int
            or type(self.safety_tokens) is not int
            or self.safety_tokens < 0
            or self.context_window <= self.safety_tokens + self.output_budgets[0]
        ):
            raise ValueError("Invalid context policy")


class ContextBudgetExceeded(RuntimeError):
    def __init__(self, audit):
        self.audit = audit
        super().__init__(
            f"Protected input has {audit['input_tokens']} tokens; cannot fit the minimum output budget"
        )


class VllmTokenCounter:
    """Use the running server's tokenizer, chat template, tools and generation prefix.

    The installed vLLM /tokenize route accepts overlength inputs without generating
    tokens. Refuse a mismatched window rather than silently use a smaller server.
    """

    def __init__(self, base_url, model, api_key, policy, timeout=60):
        parts = urllib.parse.urlsplit(base_url)
        path = parts.path.rstrip("/")
        if path.endswith("/chat/completions"):
            path = path[: -len("/chat/completions")]
        if path.endswith("/v1"):
            path = path[:-3]
        self.url = urllib.parse.urlunsplit((parts.scheme, parts.netloc, path + "/tokenize", "", ""))
        self.model, self.api_key, self.policy, self.timeout = model, api_key, policy, timeout

    def __call__(self, messages, tools):
        body = dict(model=self.model, messages=messages, add_generation_prompt=True, add_special_tokens=False)
        if tools is not None:
            body["tools"] = tools
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        count = result.get("count")
        if type(count) is not int or count < 0:
            raise ValueError("Tokenization endpoint returned an invalid count")
        if result.get("max_model_len") != self.policy.context_window:
            raise ValueError("Inference server must use --max-model-len " + str(self.policy.context_window))
        return count


def compression_candidates(messages):
    """Conservative field omission: preserve all SQL, schema and latest feedback.

    Never summarize with another model, infer a verdict, remove a message or break
    a tool-call pair. Unknown tool payloads are kept verbatim. Each omitted field
    has a hash and an explicit marker, and the complete payload remains in logs.
    """
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    calls = {c["id"]: c["function"]["name"] for m in messages for c in (m.get("tool_calls") or [])}
    for i in tool_indices[:-1]:
        message = messages[i]
        try:
            value = json.loads(message["content"])
        except (ValueError, TypeError):
            continue
        if not isinstance(value, dict):
            continue
        name = calls.get(message.get("tool_call_id"))
        fields = []
        if name == "get_base_sql_info":
            # Retain schema/constraints/indexes; only omit the old estimated plan.
            fields = ["plan"]
        elif name == "compare_sql":
            fields = ["evidence", "hints", "summary", "error"]
        for field in fields:
            if field not in value:
                continue
            # Small diagnostic fields are more useful than the omission marker.
            if len(json.dumps(value[field], ensure_ascii=False)) < 1024:
                continue
            old = value.pop(field)
            marker = dict(field=field, sha256=digest(old), reason="older_tool_feedback_omitted")
            value.setdefault("_context_compression", []).append(marker)
            yield i, json.dumps(value, ensure_ascii=False), marker


def prepare_request(messages, tools, count_tokens, policy=None, max_tokens=8192):
    policy = policy or ContextPolicy()
    budgets = [n for n in policy.output_budgets if n <= max_tokens]
    if not budgets:
        raise ValueError("Requested output limit is below the minimum context policy budget")
    sent = copy.deepcopy(messages)
    original_tokens = count_tokens(sent, tools)
    current_tokens = original_tokens
    changes = []
    preferred_limit = policy.context_window - policy.safety_tokens - budgets[0]
    if current_tokens > preferred_limit:
        for index, content, marker in compression_candidates(messages):
            previous_content = sent[index]["content"]
            sent[index]["content"] = content
            candidate_tokens = count_tokens(sent, tools)
            if candidate_tokens >= current_tokens:
                sent[index]["content"] = previous_content
                continue
            current_tokens = candidate_tokens
            changes.append(
                dict(
                    message_index=index,
                    tool_call_id=sent[index].get("tool_call_id"),
                    **marker,
                    replacement_content=content,
                )
            )
            if current_tokens <= preferred_limit:
                break
    output = next(
        (n for n in budgets if current_tokens + n + policy.safety_tokens <= policy.context_window), None
    )
    audit = dict(
        policy=asdict(policy),
        original_input_tokens=original_tokens,
        input_tokens=current_tokens,
        output_budget=output,
        requested_max_tokens=max_tokens,
        input_sha256=digest(sent),
        original_input_sha256=digest(messages),
        tools_sha256=digest(tools),
        compressions=changes,
        reason="context_exhausted"
        if output is None
        else "reduced_output_budget"
        if output < budgets[0]
        else "compressed_history"
        if changes
        else "full_context",
    )
    if output is None:
        raise ContextBudgetExceeded(audit)
    return sent, output, audit


def install(benchmark, policy=None, counter_factory=VllmTokenCounter):
    """Install only in the new evaluation process, after JSON recovery hooks."""
    policy = policy or ContextPolicy()
    if getattr(benchmark, "_dynamic_context_policy", None) is not None:
        if benchmark._dynamic_context_policy != policy:
            raise ValueError("A different context policy is already installed")
        return benchmark
    active = contextvars.ContextVar("sql_eval_context_events", default=None)
    original_chat, original_collect = benchmark.call_chat_completion, benchmark.collect_episode

    def chat(
        messages,
        model,
        api_key,
        base_url,
        temperature,
        max_tokens,
        retries,
        timeout_sec,
        tools=None,
        seed=None,
        reasoning_effort=None,
        wire_api="chat_completions",
        response_reasoning=None,
    ):
        if wire_api != "chat_completions":
            raise ValueError("Dynamic context adapter requires the local vLLM chat endpoint")
        counter = counter_factory(base_url, model, api_key, policy, min(timeout_sec, 60))
        events = active.get()
        try:
            sent, output, audit = prepare_request(messages, tools, counter, policy, max_tokens)
        except ContextBudgetExceeded as exc:
            if events is not None:
                events.append(exc.audit)
            raise
        audit["assistant_turn"] = sum(m.get("role") == "assistant" for m in messages) + 1
        if events is not None:
            events.append(audit)
        text, raw = original_chat(
            sent,
            model,
            api_key,
            base_url,
            temperature,
            output,
            retries,
            timeout_sec,
            tools=tools,
            seed=seed,
            reasoning_effort=reasoning_effort,
            wire_api=wire_api,
            response_reasoning=response_reasoning,
        )
        usage = raw.get("usage") or {}
        audit["server_prompt_tokens"] = usage.get("prompt_tokens")
        audit["completion_tokens"] = usage.get("completion_tokens")
        finish = raw["choices"][0].get("finish_reason")
        audit["finish_reason"] = finish
        audit["output_truncated"] = finish == "length"
        actual = usage.get("prompt_tokens")
        if actual is not None and actual != audit["input_tokens"]:
            audit["token_count_mismatch"] = actual - audit["input_tokens"]
            raise RuntimeError("Tokenization and generation prompt counts differ; inspect context audit")
        return text, raw

    def collect(*args, **kwargs):
        events = []
        token = active.set(events)
        try:
            row = original_collect(*args, **kwargs)
            row["context_budget"] = dict(policy=asdict(policy), turns=events)
            if row.get("error", "").startswith("ContextBudgetExceeded:"):
                row["end_reason"] = "context_exhausted"
            return row
        finally:
            active.reset(token)

    benchmark.call_chat_completion = chat
    benchmark.collect_episode = collect
    benchmark._dynamic_context_policy = policy
    return benchmark
