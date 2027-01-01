"""One short tool schema. The SDK owns framing, negotiation and validation."""

import json
import tomllib

from mcp import Client, StdioServerParameters
from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from .query import Action, encode, estimate, query


def serve(index):
    server = MCPServer("repo-intel")

    @server.tool(
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False), structured_output=False
    )
    def repo(
        action: Action,
        q: str = "",
        path: str = "",
        budget: int = 0,
        limit: int = 20,
        offset: int = 0,
    ) -> str:
        """Local index. q: task, identifier or module/path. path narrows symbol/source or boosts task. Rows start path:lines. ? = inferred. Page with next as offset. Budget in estimated tokens."""
        return encode(query(index, action, q, path, budget, limit, offset))

    server.run(transport="stdio")


async def check(root):
    codex = tomllib.loads((root / ".codex/config.toml").read_text())["mcp_servers"]["repo-intel"]
    claude = json.loads((root / ".mcp.json").read_text())["mcpServers"]["repo-intel"]
    for cfg in (codex, claude):
        if [cfg["command"], *cfg["args"]] != ["./repo-intel", "serve"]:
            raise RuntimeError("check project MCP configuration")
    params = StdioServerParameters(command=str(root / "repo-intel"), args=["serve"], cwd=str(root))
    async with Client(params, read_timeout_seconds=30) as client:
        tools = await client.list_tools()
        if [t.name for t in tools.tools] != ["repo"]:
            raise RuntimeError("missing repo tool")
        result = await client.call_tool("repo", {"action": "status"})
        if result.is_error or not json.loads(result.content[0].text)["fresh"]:
            raise RuntimeError("MCP status failed")
        probe = await client.call_tool("repo", {"action": "symbol", "q": "build_graph", "limit": 1})
        if probe.is_error or not json.loads(probe.content[0].text)["results"]:
            raise RuntimeError("MCP build_graph lookup failed")
        return {
            "ready": True,
            "configs": ["codex", "claude"],
            "tool_est_tokens": estimate(
                tools.model_dump(mode="json", by_alias=True, exclude_none=True)
            ),
        }
