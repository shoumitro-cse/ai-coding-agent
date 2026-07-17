"""integrations/mcp/adapter.py — `McpToolAdapter`."""
from __future__ import annotations

from agent.integrations.mcp.client import McpClient
from agent.tools.base import Tool, ToolResult


class McpToolAdapter(Tool):
    def __init__(self, client: McpClient, name: str, schema: dict, remote_name: str | None = None) -> None:
        self._client = client
        self.name = name
        self._remote_name = remote_name or name
        self.schema = schema

    def run(self, **kwargs) -> ToolResult:
        try:
            data = self._client.call_tool(self._remote_name, kwargs)
        except Exception as e:
            return ToolResult(ok=False, error=str(e))

        return ToolResult(ok=True, data=self._primary_output(data), meta={"mcp": data})

    @staticmethod
    def _primary_output(data):
        if isinstance(data, dict):
            structured = data.get("structuredContent")
            if structured is not None:
                return structured
            text = data.get("text")
            if isinstance(text, str) and text.strip():
                return text
            content = data.get("content")
            if isinstance(content, list):
                parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                joined = "\n".join(part for part in parts if part)
                if joined:
                    return joined
        return data
