"""Parse complete native tool calls, allowing literal TAB/LF/CR in JSON strings."""

import hashlib
import json
import re
from dataclasses import dataclass, field

from .contracts import validate_arguments

BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key: " + key)
        value[key] = item
    return value


def reject_constant(value):
    raise ValueError("Non-JSON constant: " + value)


def load_json(text, *, strict=True):
    return json.loads(text, strict=strict, object_pairs_hook=unique_object, parse_constant=reject_constant)


@dataclass
class ParsedTurn:
    content: str
    calls: list = field(default_factory=list)
    format: str = "no_call"
    error: str | None = None

    def audit(self, raw):
        result = dict(
            format=self.format, error=self.error, raw_sha256=hashlib.sha256(raw.encode()).hexdigest()
        )
        if self.format != "strict":
            result["raw_response"] = raw
        return result


def parse_tool_text(text: str, *, complete=True) -> ParsedTurn:
    """Only execute a single terminal tool block outside reasoning/code fences."""

    def reject(reason):
        return ParsedTurn(text, format="invalid", error=reason)

    if "<tool_call>" not in text and "</tool_call>" not in text:
        return ParsedTurn(text, error=None if complete else "Generation truncated")
    if not complete:
        return reject("Generation truncated; emit one complete tool call")
    matches = list(BLOCK.finditer(text))
    if len(matches) != 1 or text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        return reject("Exactly one complete tool call per assistant turn is required")
    match = matches[0]
    prefix = text[: match.start()]
    if text[match.end() :].strip():
        return reject("Unexpected text after tool call")
    if prefix.count("<think>") > prefix.count("</think>") or prefix.count("```") % 2:
        return reject("Tool call is inside reasoning or a code fence")
    block = match[1]
    mode = "strict"
    try:
        try:
            value = load_json(block)
        except json.JSONDecodeError as exc:
            if exc.msg != "Invalid control character at" or block[exc.pos] not in "\t\n\r":
                raise
            if any(ord(char) < 32 and char not in "\t\n\r" for char in block):
                raise ValueError("Unsupported control character")
            value = load_json(block, strict=False)
            mode = "control_char_recovery"
        if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
            raise ValueError("Expected exactly name and arguments")
        validate_arguments(value["name"], value["arguments"])
    except (ValueError, TypeError) as exc:
        return reject(str(exc))
    return ParsedTurn(prefix.rstrip(), calls=[value], format=mode)
