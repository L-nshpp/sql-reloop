"""Recover literal TAB/LF/CR characters inside complete tool JSON strings."""

import contextvars
import copy
import json
import re
import uuid

BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError("Non-JSON constant: " + value)


def recover_response(raw):
    choices = raw.get("choices") or []
    if len(choices) != 1:
        return raw, None
    choice = choices[0]
    message = choice.get("message") or {}
    text = message.get("content")
    if message.get("tool_calls") or not isinstance(text, str) or "<tool_call>" not in text:
        return raw, None
    event = dict(
        recovered=False,
        original_finish_reason=choice.get("finish_reason"),
        original_message=copy.deepcopy(message),
    )

    def reject(reason):
        event["reason"] = reason
        return raw, event

    if choice.get("finish_reason") != "stop":
        return reject("Only complete stopped responses are eligible")
    matches = list(BLOCK.finditer(text))
    if len(matches) != 1 or text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        return reject("Require exactly one complete tool block")
    match = matches[0]
    if text[match.end() :].strip():
        return reject("Unexpected text after tool block")
    prefix = text[: match.start()]
    if prefix.count("<think>") > prefix.count("</think>") or prefix.count("```") % 2:
        return reject("Tool block occurs inside reasoning or a code fence")
    block = match.group(1)
    try:
        json.loads(block, object_pairs_hook=unique_object, parse_constant=reject_constant)
        return reject("Already valid JSON; outside this recovery scope")
    except json.JSONDecodeError as exc:
        if exc.msg != "Invalid control character at" or block[exc.pos] not in "\t\n\r":
            return reject("Not a supported unescaped control character")
    except ValueError as exc:
        return reject(str(exc))
    if any(ord(c) < 32 and c not in "\t\n\r" for c in block):
        return reject("Unsupported control character")
    try:
        value = json.loads(
            block, strict=False, object_pairs_hook=unique_object, parse_constant=reject_constant
        )
    except ValueError as exc:
        return reject("Other JSON defect: " + str(exc))
    if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
        return reject("Unexpected tool envelope")
    name, args = value["name"], value["arguments"]
    if name not in ("get_base_sql_info", "compare_sql", "submit_sql") or not isinstance(args, dict):
        return reject("Unknown tool or invalid arguments")
    if name == "get_base_sql_info":
        if args:
            return reject("Info tool takes no arguments")
    elif set(args) != {"sql"} or not isinstance(args["sql"], str) or not args["sql"].strip():
        return reject("SQL tool requires exactly one nonempty SQL string")
    arguments = json.dumps(args, ensure_ascii=False)
    assert json.loads(arguments) == args  # Preserve every SQL character, including literals.
    call = dict(
        id="call_jsonfix_" + uuid.uuid4().hex, type="function", function=dict(name=name, arguments=arguments)
    )
    result = copy.deepcopy(raw)
    result["choices"][0]["message"] = {**message, "content": prefix.rstrip(), "tool_calls": [call]}
    result["choices"][0]["finish_reason"] = "tool_calls"
    event.update(
        recovered=True,
        reason="Escaped literal JSON string control characters",
        recovered_call=copy.deepcopy(call),
        sql_rewritten=False,
    )
    return result, event


def install(benchmark):
    if getattr(benchmark, "_control_json_recovery_installed", False):
        return benchmark
    events = contextvars.ContextVar("tool_json_recovery_events", default=None)
    original_chat = benchmark.call_chat_completion
    original_collect = benchmark.collect_episode

    def chat(*args, **kwargs):
        text, raw = original_chat(*args, **kwargs)
        fixed, event = recover_response(raw)
        if event is not None:
            messages = args[0] if args else kwargs["messages"]
            event["assistant_message_index"] = len(messages)
            active = events.get()
            if active is not None:
                active.append(event)
        if fixed is not raw:
            text = fixed["choices"][0]["message"].get("content") or ""
        return text, fixed

    def collect(*args, **kwargs):
        record = []
        token = events.set(record)
        try:
            row = original_collect(*args, **kwargs)
            row["tool_json_recovery"] = dict(
                policy="literal_TAB_LF_CR_only_v1",
                recovered_calls=sum(e["recovered"] for e in record),
                events=record,
            )
            return row
        finally:
            events.reset(token)

    benchmark.call_chat_completion = chat
    benchmark.collect_episode = collect
    benchmark._control_json_recovery_installed = True
    return benchmark
