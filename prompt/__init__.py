"""Shared editable prompts and tool definitions."""

import json
from importlib.resources import files

PROMPT_CONTRACT_VERSION = "sql_rewrite_v14_explicit_order_v1"
ACTIVE_TOOL_NAMES = ("get_base_sql_info", "compare_sql", "submit_sql")


def read_template(name):
    return files(__package__).joinpath(name).read_text(encoding="utf-8")


SYSTEM_PROMPT = read_template("agent_system.txt")
USER_TEMPLATE = read_template("agent_user.txt")
TOOL_SCHEMAS = json.loads(read_template("tools.json"))


def budget_update(turns_left, tools_left):
    return read_template("budget_user.txt").format(turns_left=turns_left, tools_left=tools_left)

