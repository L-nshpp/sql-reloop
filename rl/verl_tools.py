"""Thin verl tools: all database execution is remote."""

import json

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema

from .contracts import CURRENT_EPISODE, TOOL_SCHEMAS


class _ExactToolSchema(OpenAIFunctionToolSchema):
    # verl's base schema otherwise drops the benchmark's additionalProperties.
    def model_dump(self, **kwargs):
        result = super().model_dump(**kwargs)
        result["function"]["parameters"]["additionalProperties"] = False
        return result


class _SqlTool(BaseTool):
    tool_name = ""

    def __init__(self, config, tool_schema=None):
        if tool_schema is not None:
            raise ValueError("SQL schemas are defined in this tool file")
        super().__init__(config=config, tool_schema=self.get_openai_tool_schema())

    def get_openai_tool_schema(self):
        raw = next(s for s in TOOL_SCHEMAS if s["function"]["name"] == self.tool_name)
        return _ExactToolSchema.model_validate(raw)

    async def execute(self, instance_id, parameters, **kwargs):
        # ToolAgentLoop creates/releases BaseTool instances per *call*. Never put
        # connection/PASS state in those transient instance IDs.
        import asyncio

        from verl.tools.schemas import ToolResponse

        episode = CURRENT_EPISODE.get()
        if episode is None:
            raise RuntimeError("Use sql_benchmark_agent; generic tool_agent has no SQL episode lifetime")
        result, ended = await asyncio.to_thread(episode.call, self.tool_name, parameters)
        return (
            ToolResponse(text=json.dumps(result, ensure_ascii=False, default=str)),
            0.0,
            {"terminate": ended},
        )


class GetBaseSqlInfoTool(_SqlTool):
    tool_name = "get_base_sql_info"


class CompareSqlTool(_SqlTool):
    tool_name = "compare_sql"


class SubmitSqlTool(_SqlTool):
    tool_name = "submit_sql"
