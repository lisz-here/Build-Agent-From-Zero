from __future__ import annotations

import os
import warnings
from typing import Any

from langchain_core._api import LangChainBetaWarning
from langchain_core.tools import BaseTool

with warnings.catch_warnings():
    warnings.simplefilter("ignore", LangChainBetaWarning)
    from langchain.mcp import MCPAdapter


DEFAULT_FIRECRAWL_MCP_URL = "https://mcp.firecrawl.dev/v2/mcp"


async def load_firecrawl_tools(config: dict[str, Any]) -> list[BaseTool]:
    """Discover Firecrawl MCP tools when the integration is enabled.

    The remote endpoint also supports a limited keyless tier. When a key is
    available, prefer the environment so a checked-in config never needs to
    contain it; a local ``api_key`` value remains available as a fallback.
    """
    firecrawl_config = config.get("firecrawl", {})
    if not isinstance(firecrawl_config, dict) or not bool(
        firecrawl_config.get("enabled", False)
    ):
        return []

    url = str(firecrawl_config.get("url") or DEFAULT_FIRECRAWL_MCP_URL).strip()
    if not url.startswith(("https://", "http://")):
        raise ValueError("[mcp.firecrawl].url must be an HTTP(S) URL")

    api_key = str(
        os.getenv("FIRECRAWL_API_KEY") or firecrawl_config.get("api_key") or ""
    ).strip()
    connection: dict[str, Any] = {"url": url}
    if api_key:
        connection["headers"] = {"Authorization": f"Bearer {api_key}"}

    try:
        async with MCPAdapter({"mcpServers": {"firecrawl": connection}}) as adapter:
            return await adapter.list_tools(cache_mode="bypass")
    except Exception as exc:
        raise ValueError(
            "Unable to connect to the Firecrawl MCP server. Check "
            "[mcp.firecrawl].url, network access, and FIRECRAWL_API_KEY."
        ) from exc
