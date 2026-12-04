import os
from typing import ClassVar
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from agents.mcp import (
    DEFAULT_FIRECRAWL_MCP_URL,
    load_firecrawl_tools,
)


class _FakeAdapter:
    targets: ClassVar[list] = []

    def __init__(self, target) -> None:
        self.target = target
        self.targets.append(target)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args) -> None:
        return None

    async def list_tools(self, *, cache_mode: str):
        assert cache_mode == "bypass"
        return ["firecrawl_search"]


class FirecrawlMCPTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        _FakeAdapter.targets.clear()

    async def test_disabled_integration_does_not_connect(self) -> None:
        with patch("agents.mcp.MCPAdapter", _FakeAdapter):
            tools = await load_firecrawl_tools({"firecrawl": {"enabled": False}})

        self.assertEqual(tools, [])
        self.assertEqual(_FakeAdapter.targets, [])

    async def test_keyless_connection_uses_official_endpoint(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("agents.mcp.MCPAdapter", _FakeAdapter),
        ):
            tools = await load_firecrawl_tools({"firecrawl": {"enabled": True}})

        self.assertEqual(tools, ["firecrawl_search"])
        self.assertEqual(
            _FakeAdapter.targets,
            [{"mcpServers": {"firecrawl": {"url": DEFAULT_FIRECRAWL_MCP_URL}}}],
        )

    async def test_environment_key_becomes_bearer_header(self) -> None:
        config = {
            "firecrawl": {
                "enabled": True,
                "api_key": "config-key",
            }
        }
        with (
            patch.dict(os.environ, {"FIRECRAWL_API_KEY": "environment-key"}),
            patch("agents.mcp.MCPAdapter", _FakeAdapter),
        ):
            await load_firecrawl_tools(config)

        connection = _FakeAdapter.targets[0]["mcpServers"]["firecrawl"]
        self.assertEqual(
            connection["headers"],
            {"Authorization": "Bearer environment-key"},
        )

    async def test_invalid_url_is_rejected_before_connecting(self) -> None:
        with self.assertRaisesRegex(ValueError, "HTTP"):
            await load_firecrawl_tools(
                {"firecrawl": {"enabled": True, "url": "not-a-url"}}
            )

        self.assertEqual(_FakeAdapter.targets, [])
