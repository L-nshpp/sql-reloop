#!/usr/bin/env python3
"""Benchmark: load slow SQL, run the model/tool episode, then measure QEP Execution Time."""

from __future__ import annotations

import fcntl
import json
import math
import os
import random
import shlex
import stat
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any


from .db_backend import DatabaseSnapshot as DatabaseSnapshot
from .db_backend import (
    SqlToolState as EpisodeTools,
)
from .db_backend import (
    compare_sql_results,
    connect_postgres,
    execution_error_feedback,
    get_plan,
    sql_identity,
    transaction,
    validate_sql,
)
from .db_backend import read_metadata as read_metadata
from .prompts import PROMPT_CONTRACT_VERSION as PROMPT_CONTRACT_VERSION
from .prompts import SYSTEM_PROMPT, TOOL_SCHEMAS, USER_TEMPLATE
from .timing import ADAPTIVE_POLICY, FIXED_POLICY, MAX_RUNS, POLICIES, checked_run_count, target_runs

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


# Database execution lock

DATABASE_LOCK = Path(os.environ.get("SQL_RL_DATABASE_LOCK", "outputs/.database.lock"))


# Model/tool interaction and budget reminders


def collect_episode(item, args, dsn, *, snapshot=None):
    arm, seed = "F", 0
    start = time.monotonic()
    database_scale = getattr(args, "database_scale", 1)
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
                        "content": f"Budget update (including the upcoming turn):\n"
                        f"Remaining assistant turns: {args.max_turns - row['summary']['assistant_turns']}\n"
                        f"Remaining tool calls: {args.max_tools - row['summary']['tool_calls']}",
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


# Final measurement: adaptive 1/2/3 runs per side; stop on timeout

EXPLAIN = "EXPLAIN (ANALYZE, BUFFERS, VERBOSE, FORMAT JSON, TIMING OFF, SUMMARY ON) "


def measure_database(conn, sql, snapshot=None, *, timeout_ms=None):
    validate_sql(sql)
    started = time.monotonic()
    started_at = time.time()
    with transaction(conn, snapshot):
        with conn.cursor() as cur:
            if timeout_ms is not None:
                cur.execute("SELECT set_config('statement_timeout', %s, true)", (str(timeout_ms),))
            cur.execute(EXPLAIN + sql)
            document = cur.fetchone()[0][0]
    elapsed = float(document["Execution Time"])
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid PostgreSQL Execution Time")
    from .timing_diagnostics import summarize_analyze

    ended_at = time.time()
    wall_ms = (time.monotonic() - started) * 1000
    return {
        "execution_time_ms": elapsed,
        "planning_time_ms": document.get("Planning Time"),
        "client_wall_ms": wall_ms,
        "started_at_unix": started_at,
        "ended_at_unix": ended_at,
        "backend_pid": conn.get_backend_pid(),
        "diagnostics": summarize_analyze(document),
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
    timing_policy=ADAPTIVE_POLICY,
    unchanged_qep_policy="measure",
    connection=None,
    shared_timing=None,
    timing_refinement=False,
):
    if unchanged_qep_policy not in {"measure", "zero"}:
        raise ValueError("Unknown unchanged QEP policy")
    if timing_policy not in POLICIES:
        raise ValueError(f"Unknown timing policy: {timing_policy!r}")
    if type(timing_refinement) is not bool or (timing_refinement and timing_policy == FIXED_POLICY):
        raise ValueError("Refinement requires an adaptive timing policy and a boolean switch")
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
        "requested_runs": MAX_RUNS,
        "timing_scope": "database_execution",
        "timing_policy": timing_policy,
        "timing_runs_target": {},
        "timeout_budget_sec": timeout,
        "warmup_runs_per_side": 1,
        "measurement": EXPLAIN.strip(),
        "terminal_workers": 1,
        "optimization_positive": False,
        "needs_followup": False,
    }
    from .timing_refinement import Refiner, near_boundary, quality

    refiner = Refiner(result, timeout) if timing_refinement else None
    if refiner:
        result.update(requested_runs=5, initial_max_runs=MAX_RUNS)
    if candidate is None:
        return result
    result["return_base"] = sql_identity(base) == sql_identity(candidate)
    if result["return_base"]:
        # Returning the original SQL earns a fixed reward, independent of time.
        # Do not claim execution-based correctness or manufacture timing samples.
        result.update(
            status="base_fallback_unmeasured",
            correctness_basis="sql_identity",
            requested_runs=0,
            warmup_runs_per_side=0,
            measurement=None,
            total_seconds=0.0,
            reason="Original SQL returned; no terminal execution or timing required",
        )
        return result
    conn = None
    phase, side = "validation", "base"
    started = time.monotonic()
    try:
        conn = connection if connection is not None else connect_postgres(dsn, timeout)
        # Ordinary EXPLAIN gates performance credit. By default, unchanged QEP
        # still undergoes validation/timing to preserve correctness/process credit.
        # The earlier zero-total shortcut is available only when explicitly selected.
        from .qep import compare_plans

        phase, side = "qep", "base"
        with transaction(conn, snapshot):
            base_plan = get_plan(conn, base)
            side = "candidate"
            candidate_plan = get_plan(conn, candidate)
        result["qep"] = compare_plans(base_plan, candidate_plan)
        if not result["qep"]["changed"] and unchanged_qep_policy == "zero":
            result.update(
                status="unchanged_qep_unmeasured",
                correctness_basis="not_evaluated",
                requested_runs=0,
                warmup_runs_per_side=0,
                measurement=None,
                reason="Unchanged physical plan structure; no terminal execution required",
            )
            return result
        phase, side = "validation", "base"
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
                timeout_kind="sql_execution" if "EXECUTION_TIMEOUT" in check.get("tags", []) else None,
            )
            return result
        result["is_match"] = True
        result["original_base_result_verified"] = True
        result["result_quality"] = check.get("result_quality")
        labels = [("base", base), ("optimized", candidate)]
        if shared_timing is not None:
            from .timing import SHARED_POLICY

            if timing_policy != SHARED_POLICY:
                raise ValueError("Shared evidence requires its explicit timing policy")
            publish_base = shared_timing.get("publish_base")
            for side, sql in labels:
                reused = shared_timing.get("base") if side == "base" else None
                if reused is not None:
                    result["base_measurement_id"] = reused["measurement_id"]
                    result["base_measurement_reused"] = True
                    result["base_time_runs_ms"] = list(reused["runs"])
                    result["timing_runs_target"]["base"] = len(reused["runs"])
                    result["warmup"].append({**reused["warmup"], "reused": True})
                    result["samples"].extend({**s, "reused": True} for s in reused["samples"])
                    if refiner:
                        import copy

                        result["timing_refinement"]["sides"]["base"] = copy.deepcopy(reused["refinement"])
                        result["timing_refinement"]["sides"]["base"]["reused"] = True
                    continue
                phase = "warmup"
                if side == "base":
                    result["original_base_executions"] += 1
                warmup = {"query": side, **measure_database(conn, sql, snapshot)}
                result["warmup"].append(warmup)
                phase = "measurement"
                runs, samples = [], []
                for i in range(MAX_RUNS):
                    if side == "base":
                        result["original_base_executions"] += 1
                    sample = {"round": i + 1, "query": side, **measure_database(conn, sql, snapshot)}
                    samples.append(sample)
                    result["samples"].append(sample)
                    runs.append(sample["execution_time_ms"])
                    result[side + "_time_runs_ms"] = list(runs)
                    target = target_runs(timing_policy, runs[0], side)
                    result["timing_runs_target"][side] = target
                    if len(runs) == target:
                        break
                if refiner:
                    refiner.refine(side, sql, conn, snapshot, measure_database, near_boundary(result))
                    runs = result[side + "_time_runs_ms"]
                    samples = [s for s in result["samples"] if s["query"] == side]
                if side == "base" and publish_base:
                    publish_base(
                        dict(
                            runs=runs,
                            warmup=warmup,
                            samples=samples,
                            **(
                                {"refinement": result["timing_refinement"]["sides"]["base"]}
                                if refiner
                                else {}
                            ),
                        )
                    )
                    result["base_measurement_reused"] = False
        else:
            phase = "warmup"
            for side, sql in labels:
                if side == "base":
                    result["original_base_executions"] += 1
                sample = measure_database(conn, sql, snapshot)
                result["warmup"].append({"query": side, **sample})
            phase = "measurement"
            targets = result["timing_runs_target"]
            for round_index in range(MAX_RUNS):
                order = list(labels)
                if (round_index + int(candidate_first)) % 2:
                    order.reverse()
                for side, sql in order:
                    if len(result[side + "_time_runs_ms"]) >= targets.get(side, MAX_RUNS):
                        continue
                    if side == "base":
                        result["original_base_executions"] += 1
                    sample = measure_database(conn, sql, snapshot)
                    result["samples"].append({"round": round_index + 1, "query": side, **sample})
                    result[side + "_time_runs_ms"].append(sample["execution_time_ms"])
                    if side not in targets:
                        targets[side] = target_runs(timing_policy, sample["execution_time_ms"], side)
            if refiner:
                boundary = near_boundary(result)
                for side, sql in labels:
                    refiner.refine(side, sql, conn, snapshot, measure_database, boundary)
        result["timing_quality"] = {
            side: quality([s for s in result["samples"] if s["query"] == side]) for side, _ in labels
        }
        if refiner:
            result["timing_refinement"]["near_boundary_after"] = near_boundary(result)
            result["timing_refinement"]["unresolved"] = near_boundary(result) or any(
                e["unresolved"] for e in result["timing_refinement"]["sides"].values()
            )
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
            status="measured",
            speedup=result["base_time_ms"] / result["optimized_time_ms"],
            speedup_kind=(
                "database_execution_three_run_medians"
                if timing_policy == FIXED_POLICY
                else "database_execution_shared_base_three_candidate_adaptive_medians"
                if shared_timing is not None
                else "database_execution_adaptive_medians"
            ),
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
            timeout_kind="sql_execution" if "EXECUTION_TIMEOUT" in failure["tags"] else None,
        )
        # No medians or speedup are derived from incomplete measurement sets.
    finally:
        if conn is not None and connection is None:
            conn.close()
        result["total_seconds"] = time.monotonic() - started
    return result


# Coverage, workflow costs, and valid performance results


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def speedup_eligible(ep):
    try:
        for side in ("base", "optimized"):
            checked_run_count(ep, side)
    except (ValueError, TypeError):
        return False
    return (
        ep.get("status") == "measured"
        and ep.get("is_match") is True
        and not ep.get("return_base")
        and ep.get("original_base_result_verified") is True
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
    "temperature": 0.8,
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
