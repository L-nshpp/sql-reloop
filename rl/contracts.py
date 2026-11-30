"""Shared model-visible contract; no database or verl imports."""

import hashlib
import math
from contextvars import ContextVar

from prompt import TOOL_SCHEMAS as TOOL_SCHEMAS

ACTIVE_TOOL_NAMES = ("get_base_sql_info", "compare_sql", "submit_sql")
CURRENT_EPISODE = ContextVar("sql_episode", default=None)



def normalize_item(extra):
    base = extra.get("base_sql")
    if not isinstance(base, str) or not base.strip():
        raise ValueError("extra_info.base_sql must be a nonempty SQL string")
    database = extra.get("database", extra.get("db", "tpch"))
    if database not in ("tpch", "tpcds"):
        raise ValueError("database must be tpch or tpcds")
    query_id = extra.get("query_id")
    if not isinstance(query_id, str) or not query_id:
        raise ValueError("extra_info.query_id is required")
    scale = extra.get("database_scale", 1)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("database_scale must be a finite positive number")
    return dict(
        database_scale=scale,
        query_id=query_id,
        template_id=extra.get("template_id", query_id),
        database=database,
        base_sql=base,
        base_sql_sha256=hashlib.sha256(base.encode()).hexdigest(),
    )


def initial_messages(item, *, max_turns=8, max_tools=6, scale=1):
    from . import prompts

    return [
        dict(role="system", content=prompts.SYSTEM_PROMPT),
        dict(
            role="user",
            content=prompts.USER_TEMPLATE.format(
                database=item["database"],
                scale=scale,
                turns_left=max_turns,
                tools_left=max_tools,
                base_sql=item["base_sql"],
            ),
        ),
    ]


def validate_arguments(name, arguments):
    if name not in ACTIVE_TOOL_NAMES or not isinstance(arguments, dict):
        raise ValueError("Invalid tool name or arguments")
    expected = set() if name == "get_base_sql_info" else {"sql"}
    if set(arguments) != expected:
        raise ValueError("Invalid tool arguments")
    if expected and (not isinstance(arguments["sql"], str) or not arguments["sql"].strip()):
        raise ValueError("sql must be a nonempty string")
