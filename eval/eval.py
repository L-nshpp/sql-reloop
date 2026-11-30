#!/usr/bin/env python3
"""Benchmark: load slow SQL, run the model/tool episode, then measure QEP Execution Time."""

from __future__ import annotations

from prompt import budget_update

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import shlex
import stat
import random
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any


from .prompts import PROMPT_CONTRACT_VERSION, SYSTEM_PROMPT, TOOL_SCHEMAS, USER_TEMPLATE
from .tools import (
    DatabaseSnapshot,
    EpisodeTools,
    compare_sql_results,
    connect_postgres,
    execution_error_feedback,
    get_plan,
    read_metadata,
    sql_identity,
    transaction,
    validate_sql,
)

# Model APIs: Chat Completions / Responses


def normalize_base_url(base_url: str, wire_api: str = "chat_completions") -> str:
    base = base_url.rstrip("/")
    endpoint = "responses" if wire_api == "responses" else "chat/completions"
    if base.endswith(f"/{endpoint}"):
        return base
    return f"{base}/{endpoint}"


def _responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for tool in tools:
        function = tool.get("function") or {}
        converted.append({"type": "function", **function})
    return converted


def _responses_input(
    messages: list[dict[str, Any]],
    response_reasoning: list[list[dict[str, Any]]] | None,
) -> tuple[str, list[dict[str, Any]]]:
    instructions = "\n\n".join(
        str(message.get("content") or "") for message in messages if message.get("role") == "system"
    )
    input_items = []
    assistant_index = 0
    reasoning_history = response_reasoning or []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        if role == "assistant":
            if assistant_index < len(reasoning_history):
                input_items.extend(reasoning_history[assistant_index])
            assistant_index += 1
            content = message.get("content")
            if content:
                input_items.append({"type": "message", "role": "assistant", "content": content})
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                input_items.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id"),
                        "name": function.get("name"),
                        "arguments": function.get("arguments") or "{}",
                    }
                )
            continue
        if role == "tool":
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id"),
                    "output": str(message.get("content") or ""),
                }
            )
            continue
        input_items.append({"type": "message", "role": role, "content": message.get("content") or ""})
    return instructions, input_items


def _normalize_responses_output(payload: dict[str, Any]) -> dict[str, Any]:
    text_parts = []
    tool_calls = []
    reasoning_items = []
    for item in payload.get("output") or []:
        item_type = item.get("type")
        if item_type == "reasoning":
            reasoning_items.append(item)
        elif item_type == "message":
            for block in item.get("content") or []:
                if block.get("type") == "output_text" and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
        elif item_type == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name"),
                        "arguments": item.get("arguments") or "{}",
                    },
                }
            )
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    payload["choices"] = [{"message": message}]
    payload["_response_reasoning"] = reasoning_items
    usage = payload.get("usage")
    if isinstance(usage, dict):
        usage.setdefault("prompt_tokens", usage.get("input_tokens"))
        usage.setdefault("completion_tokens", usage.get("output_tokens"))
    return payload


def call_chat_completion(
    messages: list[dict[str, Any]],
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
    retries: int,
    timeout_sec: int,
    tools: list[dict[str, Any]] | None = None,
    seed: int | None = None,
    reasoning_effort: str | None = None,
    wire_api: str = "chat_completions",
    response_reasoning: list[list[dict[str, Any]]] | None = None,
) -> tuple[str, dict[str, Any]]:
    if not api_key:
        raise RuntimeError("Missing API key. Set LLM_API_KEY or use a private --env-file.")

    if wire_api == "responses":
        instructions, input_items = _responses_input(messages, response_reasoning)
        payload = {
            "model": model,
            "instructions": instructions,
            "input": input_items,
            "max_output_tokens": max_tokens,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if tools is not None:
            payload["tools"] = _responses_tools(tools)
            payload["tool_choice"] = "auto"
            payload["parallel_tool_calls"] = False
        if reasoning_effort is not None:
            payload["reasoning"] = {"effort": reasoning_effort}
    else:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
            payload["parallel_tool_calls"] = False
        if seed is not None:
            payload["seed"] = seed
        if reasoning_effort == "none" and urllib.parse.urlsplit(base_url).hostname == "api.deepseek.com":
            payload["thinking"] = {"type": "disabled"}
        elif reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
    body = json.dumps(payload).encode("utf-8")
    url = normalize_base_url(base_url, wire_api)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_error = ""
    for attempt in range(1, retries + 1):
        started = time.time()
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
            payload_out = json.loads(raw)
            if wire_api == "responses":
                payload_out = _normalize_responses_output(payload_out)
            content = extract_message_content(payload_out)
            payload_out["_latency_sec"] = round(time.time() - started, 4)
            return content, payload_out
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:2000]
            last_error = f"HTTP {exc.code}: {err_body}"
            if exc.code not in {408, 409, 425, 429, 500, 502, 503, 504}:
                break
        except Exception as exc:  # noqa: BLE001 - preserve provider errors in trajectory.
            last_error = f"{type(exc).__name__}: {exc}"

        if attempt < retries:
            time.sleep(min(60, 2**attempt) + random.random())

    raise RuntimeError(last_error or "model request failed")


def extract_token_usage(raw_response: dict[str, Any]) -> dict[str, Any]:
    usage = raw_response.get("usage") or {}
    if not isinstance(usage, dict):
        return {}
    token_usage = {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }
    if usage.get("prompt_tokens_details") is not None:
        token_usage["prompt_tokens_details"] = usage.get("prompt_tokens_details")
    if usage.get("completion_tokens_details") is not None:
        token_usage["completion_tokens_details"] = usage.get("completion_tokens_details")
    return {key: value for key, value in token_usage.items() if value is not None}


def extract_message_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return str(content)


# Benchmark query inputs

ROOT = Path(__file__).resolve().parent


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_queries(input_jsonl=None, *, database=None, benchmark_group=None):
    if input_jsonl is None and benchmark_group is None:
        benchmark_group = "tpch"
    database_scale = None
    if benchmark_group:
        if input_jsonl:
            raise ValueError("Select either --benchmark-group or --input-jsonl")
        directory = ROOT / "benchmark"
        suite = json.loads((directory / "suite.json").read_text())
        group = suite["groups"][benchmark_group]
        if database is not None and database != group["database"]:
            raise ValueError("--database conflicts with the benchmark group")
        database = group["database"]
        database_scale = "custom ~10 GB" if database == "calcite" else 10
        input_jsonl = directory / group["path"]
    items = []
    if input_jsonl:
        for number, line in enumerate(Path(input_jsonl).read_text().splitlines(), 1):
            if not line.strip():
                continue
            data = json.loads(line)
            if not isinstance(data.get("query_id"), str) or not data["query_id"]:
                raise ValueError(f"Input row {number} requires query_id")
            validate_sql(data.get("base_sql"))
            row_database = data.get("database", database or "tpch")
            if database is not None and row_database != database:
                raise ValueError(f"Input row {number} conflicts with --database")
            if row_database not in ("tpch", "tpcds", "dsb", "calcite"):
                raise ValueError(f"Input row {number} has unsupported database")
            items.append(
                {
                    "query_id": data["query_id"],
                    "base_sql": data["base_sql"],
                    "database": row_database,
                    "template_id": data.get("template_id", data["query_id"]),
                    **({"database_scale": data["database_scale"]} if "database_scale" in data else {}),
                    "source": str(Path(input_jsonl).resolve()),
                    "source_line": number,
                }
            )
    if not items or len({i["query_id"] for i in items}) != len(items):
        raise ValueError("Input is empty or contains duplicate query IDs")
    for item in items:
        item.setdefault("database", "tpch")
        item.setdefault("template_id", item["query_id"])
        item["base_sql_sha256"] = sha256(item["base_sql"].encode())
        if database_scale is not None:
            item["database_scale"] = database_scale
    if benchmark_group and len(items) != group.get("evaluation_queries", group["queries"]):
        raise ValueError("Benchmark query count does not match suite.json")
    return items


# Model/tool interaction and budget reminders


def collect_episode(item, args, dsn, *, snapshot=None):
    arm, seed = "F", 0
    start = time.monotonic()
    database_scale = item.get("database_scale", getattr(args, "database_scale", 1))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                database=item["database"],
                scale=database_scale,
                turns_left=args.max_turns,
                tools_left=args.max_tools,
                base_sql=item["base_sql"],
            ),
        },
    ]
    row = {
        "query_id": item["query_id"],
        "template_id": item["template_id"],
        "arm": arm,
        "seed": seed,
        "messages": messages,
        "end_reason": "budget_exhausted",
        "evaluation": None,
        "summary": {
            "tokens": {},
            "assistant_turns": 0,
            "tool_calls": 0,
            "tool_seconds": {},
            "total_seconds": 0,
        },
    }
    for field in ("source_sha256", "source_dataset", "path"):
        if field in item:
            row[field] = item[field]
    gate = getattr(args, "resource_gate", nullcontext)
    if item.get("preparation"):
        row["preparation"] = item["preparation"]
    totals = defaultdict(int)
    durations = defaultdict(float)
    conn = None
    backend = None
    try:
        if item.get("load_error"):
            row["end_reason"] = "unsupported_input"
            row["error"] = item["load_error"]
            return row
        with gate():
            conn = connect_postgres(dsn, args.db_timeout_sec)
            with transaction(conn, snapshot):
                get_plan(conn, item["base_sql"])
        backend = EpisodeTools(
            conn,
            item["base_sql"],
            snapshot=snapshot,
            row_limit=args.compare_row_limit,
            timeout=args.compare_wall_timeout_sec,
        )
        response_reasoning = []
        used_ids = set()
        for _ in range(args.max_turns):
            if row["summary"]["tool_calls"] >= args.max_tools:
                break
            if row["summary"]["assistant_turns"]:
                messages.append(
                    {
                        "role": "user",
                        "content": budget_update(
                            args.max_turns - row["summary"]["assistant_turns"],
                            args.max_tools - row["summary"]["tool_calls"],
                        ),
                    }
                )
            row["summary"]["assistant_turns"] += 1
            _, raw = call_chat_completion(
                messages,
                args.model,
                args.api_key,
                args.base_url,
                args.temperature,
                args.max_tokens,
                args.api_retries,
                args.api_timeout_sec,
                tools=TOOL_SCHEMAS,
                seed=None,
                reasoning_effort=getattr(args, "reasoning_effort", None),
                wire_api=getattr(args, "wire_api", "chat_completions"),
                response_reasoning=response_reasoning,
            )
            response_reasoning.append(raw.pop("_response_reasoning", []))
            row["summary"].setdefault("model_responses", []).append(
                {
                    "turn": row["summary"]["assistant_turns"],
                    "model": raw.get("model"),
                    "response_id": raw.get("id"),
                    "request_seconds": raw.get("_latency_sec"),
                }
            )
            for k, v in extract_token_usage(raw).items():
                if k in ("prompt_tokens", "completion_tokens", "total_tokens") and v is not None:
                    totals[k] += int(v)
            finish = raw["choices"][0].get("finish_reason")
            incomplete = raw.get("incomplete_details") or {}
            row["summary"].setdefault("output_completion", []).append(
                {
                    "turn": row["summary"]["assistant_turns"],
                    "finish_reason": finish,
                    "truncated": finish == "length" or incomplete.get("reason") == "max_output_tokens",
                }
            )
            message = raw["choices"][0]["message"]
            assistant = {k: message[k] for k in ("role", "content", "tool_calls") if k in message}
            assistant["role"] = "assistant"
            calls = assistant.get("tool_calls") or []
            # Reject malformed provider envelopes before introducing dangling tool IDs.
            ids = [c.get("id") for c in calls]
            if any(not isinstance(i, str) or not i or i in used_ids for i in ids) or len(set(ids)) != len(
                ids
            ):
                raise ValueError("Provider returned invalid or reused tool_call_id")
            messages.append(assistant)
            used_ids.update(ids)
            if len(calls) > 1:
                for c in calls:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": c["id"],
                            "content": json.dumps(
                                {
                                    "error": "Only one tool call per assistant turn is allowed; no tools executed"
                                }
                            ),
                        }
                    )
                row["summary"]["protocol_errors"] = row["summary"].get("protocol_errors", 0) + 1
                continue
            if not calls:
                continue
            call = calls[0]
            name = call["function"]["name"]
            row["summary"]["tool_calls"] += 1
            tool_start = time.monotonic()
            ended = False
            try:
                arguments = json.loads(call["function"]["arguments"])
                allowed = set() if name == "get_base_sql_info" else {"sql"}
                if (
                    name not in {t["function"]["name"] for t in TOOL_SCHEMAS}
                    or not isinstance(arguments, dict)
                    or set(arguments) - allowed
                ):
                    raise ValueError("Invalid tool name or arguments")
                if name != "get_base_sql_info" and not isinstance(arguments.get("sql"), str):
                    raise ValueError("sql must be a string")
                with gate():
                    try:
                        result, ended = backend.call(name, arguments)
                    finally:
                        conn.rollback()
                if name == "compare_sql":
                    comparison = backend.take_comparison()
                    if row["evaluation"] is None:
                        row["evaluation"] = {}
                    row["evaluation"].setdefault("comparisons", []).append(
                        {"tool_call_id": call["id"], **(comparison or {"comparison_result": result})}
                    )
            except Exception as exc:
                if conn:
                    conn.rollback()
                result = {"error": type(exc).__name__ + ": " + str(exc)}
            durations[name] += time.monotonic() - tool_start
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False, default=str),
                }
            )
            if ended:
                row["end_reason"] = "submitted" if result.get("submitted") else "invalid_submission"
                break
        if row["end_reason"] == "budget_exhausted":
            row["end_reason"] = "controller_fallback"
            row["controller_fallback"] = {"return_base": True, "reason": "BUDGET_EXHAUSTED"}
    except Exception as exc:
        row["end_reason"] = "error"
        row["error"] = type(exc).__name__ + ": " + str(exc)
    finally:
        if conn:
            conn.close()
        row["summary"].update(
            tokens=dict(totals), tool_seconds=dict(durations), total_seconds=time.monotonic() - start
        )
    return row


def submitted_sql(row):
    if row["end_reason"] != "submitted":
        return None
    calls = {}
    for message in row["messages"]:
        for call in message.get("tool_calls", []):
            calls[call["id"]] = call
        if message.get("role") == "tool":
            call = calls.get(message.get("tool_call_id"))
            if call and call["function"]["name"] == "submit_sql":
                if json.loads(message["content"]).get("submitted") is True:
                    return json.loads(call["function"]["arguments"])["sql"]
    return None


# Independent final measurement: three runs of QEP Execution Time; stop on timeout

EXPLAIN = "EXPLAIN (ANALYZE, FORMAT JSON, TIMING OFF, SUMMARY ON) "


def measure_database(conn, sql, snapshot=None):
    validate_sql(sql)
    started = time.monotonic()
    with transaction(conn, snapshot):
        with conn.cursor() as cur:
            cur.execute(EXPLAIN + sql)
            document = cur.fetchone()[0][0]
    elapsed = float(document["Execution Time"])
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid PostgreSQL Execution Time")
    return {
        "execution_time_ms": elapsed,
        "planning_time_ms": document.get("Planning Time"),
        "client_wall_ms": (time.monotonic() - started) * 1000,
    }


def evaluate(
    dsn,
    base,
    candidate,
    *,
    snapshot=None,
    timeout=300,
    row_limit=1000000,
    candidate_first=False,
):
    result = {
        "status": "not_submitted" if candidate is None else "pending",
        "is_match": None,
        "return_base": False,
        "correctness_basis": "original_base_execution",
        "original_base_result_verified": False,
        "original_base_executions": 0,
        "base_time_runs_ms": [],
        "optimized_time_runs_ms": [],
        "base_time_ms": None,
        "optimized_time_ms": None,
        "speedup": None,
        "speedup_kind": None,
        "warmup": [],
        "samples": [],
        "requested_runs": 3,
        "timing_scope": "database_execution",
        "timeout_budget_sec": timeout,
        "warmup_runs_per_side": 1,
        "measurement": EXPLAIN.strip(),
        "terminal_workers": 1,
        "optimization_positive": False,
        "needs_followup": False,
    }
    if candidate is None:
        return result
    result["return_base"] = sql_identity(base) == sql_identity(candidate)
    conn = None
    phase, side = "validation", "base"
    started = time.monotonic()
    try:
        conn = connect_postgres(dsn, timeout)
        check = compare_sql_results(
            conn,
            base,
            candidate,
            snapshot=snapshot,
            row_limit=row_limit,
            wall_timeout=timeout,
        )
        result["correctness"] = check
        result["original_base_executions"] += 1
        if check["status"] not in ("MATCH_CURRENT_SNAPSHOT",):
            failed_side = check.get("failed_side", side)
            result.update(
                status=(
                    "validation_timeout"
                    if "EXECUTION_TIMEOUT" in check.get("tags", [])
                    else "result_mismatch"
                    if check["status"].startswith("MISMATCH")
                    else "validation_inconclusive"
                ),
                is_match=False if check["status"].startswith("MISMATCH") else None,
                failed_phase=phase,
                failed_side=failed_side,
                needs_followup=True,
            )
            return result
        result["is_match"] = True
        result["original_base_result_verified"] = True
        result["result_quality"] = check.get("result_quality")
        labels = [("base", base), ("optimized", candidate)]
        if result["return_base"]:
            labels = [("base", base)]
        phase = "warmup"
        for side, sql in labels:
            if side == "base":
                result["original_base_executions"] += 1
            sample = measure_database(conn, sql, snapshot)
            result["warmup"].append({"query": side, **sample})
        phase = "measurement"
        for round_index in range(3):
            order = list(labels)
            if (round_index + int(candidate_first)) % 2:
                order.reverse()
            for side, sql in order:
                if side == "base":
                    result["original_base_executions"] += 1
                sample = measure_database(conn, sql, snapshot)
                result["samples"].append({"round": round_index + 1, "query": side, **sample})
                result[side + "_time_runs_ms"].append(sample["execution_time_ms"])
        if result["return_base"]:
            result["optimized_time_runs_ms"] = list(result["base_time_runs_ms"])
        if result["base_time_runs_ms"]:
            result["base_time_ms"] = statistics.median(result["base_time_runs_ms"])
            result["base_time_range_ms"] = [
                min(result["base_time_runs_ms"]),
                max(result["base_time_runs_ms"]),
            ]
        result["optimized_time_ms"] = statistics.median(result["optimized_time_runs_ms"])
        result["candidate_time_range_ms"] = [
            min(result["optimized_time_runs_ms"]),
            max(result["optimized_time_runs_ms"]),
        ]
        result.update(
            status="base_fallback" if result["return_base"] else "measured",
            speedup=result["base_time_ms"] / result["optimized_time_ms"],
            speedup_kind="database_execution_three_run_medians",
        )
        result["optimization_positive"] = not result["return_base"] and result["speedup"] > 1.2
    except Exception as exc:
        failure = execution_error_feedback(exc, False)
        result.update(
            status="pending_timeout" if "EXECUTION_TIMEOUT" in failure["tags"] else "error",
            failed_phase=phase,
            failed_side=side,
            error=failure["summary"],
            needs_followup=True,
        )
        # No medians or speedup are derived from incomplete measurement sets.
    finally:
        if conn is not None:
            conn.close()
        result["total_seconds"] = time.monotonic() - started
    return result


# Coverage, workflow costs, and valid performance results


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def speedup_eligible(ep):
    return (
        ep.get("status") == "measured"
        and ep.get("is_match") is True
        and not ep.get("return_base")
        and ep.get("original_base_result_verified") is True
        and len(ep.get("base_time_runs_ms", [])) == len(ep.get("optimized_time_runs_ms", [])) == 3
        and isinstance(ep.get("speedup"), (int, float))
        and math.isfinite(ep["speedup"])
        and ep["speedup"] > 0
    )


def summarize(rows):
    endpoints = [(row.get("evaluation") or {}).get("endpoint") or {} for row in rows]
    measured = [ep for ep in endpoints if speedup_eligible(ep)]
    ratios = [ep["speedup"] for ep in measured]
    by_query = defaultdict(list)
    for row in rows:
        ep = (row.get("evaluation") or {}).get("endpoint") or {}
        if speedup_eligible(ep):
            by_query[row["query_id"]].append(ep["speedup"])
    query_ratios = [math.exp(statistics.mean(math.log(x) for x in values)) for values in by_query.values()]
    tool_seconds = Counter()
    for row in rows:
        tool_seconds.update(row["summary"].get("tool_seconds", {}))
    return {
        "episodes": len(rows),
        "end_reasons": dict(Counter(row["end_reason"] for row in rows)),
        "endpoint_statuses": dict(Counter(ep.get("status", "absent") for ep in endpoints)),
        "submitted": sum(row["end_reason"] == "submitted" for row in rows),
        "original_base_matches": sum(
            ep.get("is_match") is True and ep.get("original_base_result_verified") is True for ep in endpoints
        ),
        "measured_rewrites": len(measured),
        "query_count_with_speedup": len(query_ratios),
        "query_equal_weight_geomean_speedup": (
            math.exp(statistics.mean(math.log(x) for x in query_ratios)) if query_ratios else None
        ),
        "episode_median_speedup": statistics.median(ratios) if ratios else None,
        "improved_gt_1_2": sum(x > 1.2 for x in ratios),
        "regressed_lt_0_95": sum(x < 0.95 for x in ratios),
        "total_reported_tokens": sum(row["summary"]["tokens"].get("total_tokens", 0) for row in rows),
        "assistant_turns": sum(row["summary"].get("assistant_turns", 0) for row in rows),
        "tool_calls": sum(row["summary"].get("tool_calls", 0) for row in rows),
        "tool_seconds": dict(tool_seconds),
        "optimization_seconds": sum(row["summary"]["total_seconds"] for row in rows),
        "measurement_scope": "server Execution Time; failures excluded from speedup and retained in coverage",
    }


# Configuration, preflight, sequential execution, and output

DEFAULTS = {
    "database_scale": 1,
    "max_turns": 8,
    "max_tools": 6,
    "max_tokens": 8192,
    "temperature": 0.0,
    "api_timeout_sec": 300,
    "api_retries": 3,
    "db_timeout_sec": 300,
    "compare_wall_timeout_sec": 300,
    "compare_row_limit": 1000000,
    "reasoning_effort": None,
}


def read_env(path):
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise ValueError("Private env file must have mode 0600")
    allowed = {"LLM_API_KEY", "SQL_BENCHMARK_DSN", "LLM_MODEL", "LLM_BASE_URL", "LLM_WIRE_API"}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:]
        key, sep, value = line.partition("=")
        if not sep or key.strip() not in allowed:
            raise ValueError("Unsupported private env assignment")
        parts = shlex.split(value, comments=True)
        if len(parts) > 1:
            raise ValueError("Quote env values containing spaces")
        os.environ.setdefault(key.strip(), parts[0] if parts else "")


@contextmanager
def database_lock(path):
    """Serial execution across cooperating standalone eval processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def append_record(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def failed_episode(item, reason, error):
    return {
        "query_id": item["query_id"],
        "arm": "F",
        "seed": 0,
        "messages": [],
        "end_reason": reason,
        "error": error,
        "summary": {
            "tokens": {},
            "assistant_turns": 0,
            "tool_calls": 0,
            "tool_seconds": {},
            "total_seconds": 0,
        },
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="sql-evaluate also accepts --context-window N for the vLLM /tokenize guard.",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/local.json")
    parser.add_argument("--stage", choices=("preflight", "smoke", "run"), default="preflight")
    parser.add_argument("--query-ids", nargs="+")
    parser.add_argument("--input-jsonl", type=Path, help="Rows with query_id and complete base_sql")
    parser.add_argument("--database", choices=("tpch", "tpcds", "dsb", "calcite"))
    parser.add_argument(
        "--benchmark-group",
        choices=("tpch", "tpcds", "dsb", "effisql_tpch", "effisql_tpcds", "calcite"),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--dsn-file", type=Path, help='Private JSON {"tpch":"..."}; alternatively SQL_BENCHMARK_DSN'
    )
    parser.add_argument(
        "--env-file", type=Path, help="Explicit private assignments; parsed without shell execution"
    )
    parser.add_argument("--server-policy", type=Path, help="Recorded local inference policy for this run")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--wire-api", choices=("chat_completions", "responses"))
    parser.add_argument("--db-timeout-sec", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.input_jsonl is None and args.benchmark_group is None:
        args.benchmark_group = "tpch"
    config = {**DEFAULTS, **json.loads(args.config.read_text())}
    unsupported = set(config) - set(DEFAULTS) - {"name", "model", "base_url", "wire_api"}
    if unsupported:
        parser.error("Unsupported config fields: " + ", ".join(sorted(unsupported)))
    if args.env_file and not args.dry_run:
        read_env(args.env_file)
    for key, env in (("model", "LLM_MODEL"), ("base_url", "LLM_BASE_URL"), ("wire_api", "LLM_WIRE_API")):
        explicit = getattr(args, key)
        if explicit is not None:
            config[key] = explicit
        elif os.environ.get(env) and os.environ[env] != config.get(key):
            parser.error(env + " conflicts with config; clear it or use --" + key.replace("_", "-"))
    if args.db_timeout_sec is not None:
        config["db_timeout_sec"] = args.db_timeout_sec
        config["compare_wall_timeout_sec"] = args.db_timeout_sec
    for key in (
        "max_turns",
        "max_tools",
        "max_tokens",
        "api_timeout_sec",
        "api_retries",
        "db_timeout_sec",
        "compare_wall_timeout_sec",
        "compare_row_limit",
        "database_scale",
    ):
        if (
            not isinstance(config[key], (int, float))
            or isinstance(config[key], bool)
            or not math.isfinite(config[key])
            or config[key] <= 0
        ):
            parser.error(key + " must be positive")
    for key in ("max_turns", "max_tools", "max_tokens", "api_retries", "compare_row_limit"):
        if not isinstance(config[key], int):
            parser.error(key + " must be an integer")
    if config.get("wire_api") not in ("chat_completions", "responses"):
        parser.error("Invalid wire_api")
    if not config.get("model") or not config.get("base_url"):
        parser.error("model and base_url are required")
    if config["db_timeout_sec"] != config["compare_wall_timeout_sec"]:
        parser.error("Use the same SQL and complete-read timeout in strict benchmark mode")
    items = load_queries(args.input_jsonl, database=args.database, benchmark_group=args.benchmark_group)
    if args.query_ids:
        if len(args.query_ids) != len(set(args.query_ids)):
            parser.error("Duplicate query IDs")
        wanted = set(args.query_ids)
        missing = wanted - {i["query_id"] for i in items}
        if missing:
            parser.error("Unknown query IDs: " + ", ".join(sorted(missing)))
        items = [i for i in items if i["query_id"] in wanted]
    elif args.stage == "smoke":
        items = items[:1]
    return parser, args, config, items


def main(argv=None):
    parser, args, config, items = parse_args(argv)
    original_indices = {
        item["query_id"]: index
        for index, item in enumerate(load_queries(
            args.input_jsonl, database=args.database, benchmark_group=args.benchmark_group
        ))
    }
    policy = {
        "arm": "F",
        "terminal_runs": 3,
        "warmup_runs": 1,
        "terminal_workers": 1,
        "actor_timing_reuse": False,
        "scaled_fallback": False,
        "stop_terminal_on_first_timeout": True,
        "seed_sent": False,
        "correctness_basis": "original_base_execution",
    }
    if args.dry_run:
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "effective_config": config,
                    "policy": policy,
                    "query_ids": [i["query_id"] for i in items],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    dsn = os.environ.get("SQL_BENCHMARK_DSN")
    if args.dsn_file:
        if stat.S_IMODE(args.dsn_file.stat().st_mode) & 0o077:
            parser.error("Private DSN file must have mode 0600")
        databases = {item["database"] for item in items}
        if len(databases) != 1:
            parser.error("A run must select exactly one database")
        dsn = json.loads(args.dsn_file.read_text())[next(iter(databases))]
    if not dsn:
        parser.error("Set SQL_BENCHMARK_DSN or provide --dsn-file")
    api_key = os.environ.get("LLM_API_KEY", "")
    if args.stage != "preflight" and not api_key:
        parser.error("Set LLM_API_KEY or provide a private --env-file")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output_dir or Path("outputs/evaluation") / (args.stage + "_" + stamp)
    output.mkdir(parents=True, exist_ok=False)
    source_files = [ROOT / name for name in ("eval.py", "tools.py", "prompts.py")]
    run_config = {
        "effective_config": config,
        "policy": policy,
        "stage": args.stage,
        "request_parameters": {
            "model": config["model"],
            "wire_api": config["wire_api"],
            "base_url": config["base_url"],
            "max_output_tokens": config["max_tokens"],
            "temperature": config["temperature"] if config["wire_api"] == "chat_completions" else None,
            "reasoning_effort": config["reasoning_effort"],
            "seed": None,
            "parallel_tool_calls": False,
        },
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_version": PROMPT_CONTRACT_VERSION,
        "system_prompt_sha256": sha256(SYSTEM_PROMPT.encode()),
        "user_template_sha256": sha256(USER_TEMPLATE.encode()),
        "source_code_sha256": sha256(
            b"".join(p.relative_to(ROOT).as_posix().encode() + p.read_bytes() for p in source_files)
        ),
        "connection_sha256": sha256(dsn.encode()),
        "queries": [{k: v for k, v in i.items() if k != "base_sql"} for i in items],
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
    }
    run_config["original_query_indices"] = {
        item["query_id"]: original_indices[item["query_id"]] for item in items
    }
    if args.server_policy:
        run_config["server_inference_policy"] = json.loads(args.server_policy.read_text())
    write_json(output / "config.json", run_config)
    print("Output: " + str(output), flush=True)
    rows, readiness = [], []
    try:
        with (
            database_lock(Path(os.environ.get("SQL_RL_DATABASE_LOCK", "outputs/.database.lock"))),
            DatabaseSnapshot(dsn, config["db_timeout_sec"]) as database,
        ):
            run_config["database_environment"] = database.environment
            conn = connect_postgres(dsn, config["db_timeout_sec"])
            try:
                with transaction(conn, database.snapshot):
                    names = read_metadata(conn)["tables"]
                    run_config["database_metadata"] = read_metadata(conn, names)
                write_json(output / "config.json", run_config)
                for item in items:
                    entry = {"query_id": item["query_id"], "status": "ready"}
                    try:
                        with transaction(conn, database.snapshot):
                            get_plan(conn, item["base_sql"])
                    except Exception as exc:
                        entry.update(status="error", error=type(exc).__name__ + ": " + str(exc))
                    readiness.append(entry)
                    print(item["query_id"], entry["status"], flush=True)
            finally:
                conn.close()
            write_json(
                output / "preflight.json",
                {
                    "queries": readiness,
                    "checked": len(readiness),
                    "failed": sum(e["status"] != "ready" for e in readiness),
                },
            )
            if args.stage == "preflight":
                return 0 if all(e["status"] == "ready" for e in readiness) else 1
            settings = SimpleNamespace(**config, api_key=api_key, send_seed=False)
            for index, (item, ready) in enumerate(zip(items, readiness)):
                if ready["status"] != "ready":
                    row = failed_episode(item, "preflight_failed", ready["error"])
                else:
                    row = collect_episode(
                        item, settings, dsn, snapshot=database.snapshot
                    )
                row["model"] = config["model"]
                row["base_sql_sha256"] = item["base_sql_sha256"]
                row["evaluation"] = row.get("evaluation") or {}
                # Persist the model's actual output before any expensive final execution.
                append_record(output / "collection.jsonl", row)
                rows.append(row)
                # Each episode ends before timing begins; nothing exposes timings to the actor.
                try:
                    row["evaluation"]["endpoint"] = evaluate(
                        dsn,
                        item["base_sql"],
                        submitted_sql(row),
                        snapshot=database.snapshot,
                                    timeout=config["db_timeout_sec"],
                        row_limit=config["compare_row_limit"],
                        candidate_first=bool(original_indices[item["query_id"]] % 2),
                    )
                except BaseException as exc:
                    row["evaluation"]["endpoint"] = {
                        "status": "interrupted"
                        if isinstance(exc, (KeyboardInterrupt, SystemExit))
                        else "error",
                        "error": type(exc).__name__ + ": " + str(exc),
                        "speedup": None,
                        "is_match": None,
                    }
                    raise
                finally:
                    append_record(
                        output / "endpoints.jsonl",
                        {
                            "query_id": item["query_id"],
                            "model": config["model"],
                            **row["evaluation"]["endpoint"],
                        },
                    )
                    append_record(output / "trajectories.jsonl", row)
                    write_json(output / "summary.json", summarize(rows))
                print(
                    item["query_id"], row["end_reason"], row["evaluation"]["endpoint"]["status"], flush=True
                )
    finally:
        write_json(output / "summary.json", summarize(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
