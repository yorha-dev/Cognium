import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import backend.app.providers.mcp_provider as module
from backend.app.providers.mcp_provider import MCPClientProvider, MCPClientRegistry


@pytest.fixture(autouse=True)
def reset_registry():
    MCPClientRegistry._instance = None
    MCPClientRegistry._providers = []
    yield
    MCPClientRegistry._instance = None
    MCPClientRegistry._providers = []


@pytest.fixture
def provider():
    return MCPClientProvider(name="filesystem", command="python", server_script="server.py")


def make_tools(*tools):
    return SimpleNamespace(tools=list(tools))


def make_tool(name="read_file", description="Read a file", schema=None):
    return SimpleNamespace(
        name=name,
        description=description,
        input_schema=schema or {"type": "object", "properties": {"path": {"type": "string"}}},
    )


class TestMCPClientProvider:
    def test_initializes_server_parameters(self, provider):
        assert provider.server_name == "filesystem"
        assert provider._server_params.command == "python"
        assert provider._server_params.args == ["server.py"]

    def test_tools_are_none_before_initialization(self, provider):
        assert provider.tools is None

    def test_returns_prefixed_tool_names(self, provider):
        provider._tools = make_tools(make_tool("read_file"), make_tool("write_file"))

        assert provider.tools == ["filesystem_read_file", "filesystem_write_file"]

    def test_returns_empty_schema_before_initialization(self, provider):
        assert provider.get_use_schema == []

    def test_builds_function_schemas(self, provider):
        provider._tools = make_tools(make_tool())

        assert provider.get_use_schema == [
            {
                "type": "function",
                "function": {
                    "name": "filesystem_read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]

    @pytest.mark.asyncio
    async def test_initialize_discovers_tools(self, provider):
        tools = make_tools(make_tool())

        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.list_tools = AsyncMock(return_value=tools)

        with (
            patch.object(module, "Client", return_value=client),
            patch.object(module, "stdio_client"),
        ):
            await provider.initialize()

        assert provider.tools == ["filesystem_read_file"]
        client.list_tools.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_initialize_propagates_client_error(self, provider):
        client = MagicMock()
        client.__aenter__ = AsyncMock(side_effect=RuntimeError("MCP failed"))
        client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.object(module, "Client", return_value=client),
            patch.object(module, "stdio_client"),
            pytest.raises(RuntimeError, match="MCP failed"),
        ):
            await provider.initialize()

    @pytest.mark.asyncio
    async def test_call_tool_removes_server_prefix(self, provider):
        response = MagicMock()
        response.structured_content = {"result": "file content"}

        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.call_tool = AsyncMock(return_value=response)

        with (
            patch.object(module, "Client", return_value=client),
            patch.object(module, "time") as time_module,
            patch.object(module, "stdio_client"),
        ):
            time_module.perf_counter.side_effect = [1.0, 1.5]

            result = await provider.call_tool("filesystem_read_file", {"path": "/tmp/file.txt"})

        client.call_tool.assert_awaited_once_with("read_file", {"path": "/tmp/file.txt"})

        parsed = json.loads(result)
        assert parsed["content"] == "file content"
        assert parsed["metadata"]["latency"] == 0.5

    @pytest.mark.asyncio
    async def test_call_tool_accepts_unprefixed_name(self, provider):
        response = MagicMock()
        response.structured_content = {"result": "ok"}

        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.call_tool = AsyncMock(return_value=response)

        with (
            patch.object(module, "Client", return_value=client),
            patch.object(module, "stdio_client"),
        ):
            await provider.call_tool("read_file", {})

        client.call_tool.assert_awaited_once_with("read_file", {})


class TestMCPClientRegistry:
    def test_registry_is_singleton(self):
        assert MCPClientRegistry() is MCPClientRegistry()

    def test_registers_provider(self, provider):
        registry = MCPClientRegistry()

        registry.register(provider)

        assert provider in registry.providers

    @pytest.mark.asyncio
    async def test_creates_default_config_when_missing(self, tmp_path):
        registry = MCPClientRegistry()

        with patch.object(module, "PATH", (str(tmp_path), None)):
            await registry.warmup()

        config_path = tmp_path / "Config" / "mcp_config.json"

        assert config_path.exists()
        assert json.loads(config_path.read_text()) == {"mcpServers": []}
        assert not registry.providers

    @pytest.mark.asyncio
    async def test_loads_and_initializes_valid_servers(self, tmp_path):
        registry = MCPClientRegistry()
        config_dir = tmp_path / "Config"
        config_dir.mkdir()
        config_path = config_dir / "mcp_config.json"
        config_path.write_text(
            json.dumps(
                {"mcpServers": [{"filesystem": {"command": "python", "script": "server.py"}}]}
            )
        )

        provider = MagicMock()
        provider.initialize = AsyncMock()

        with (
            patch.object(module, "PATH", (str(tmp_path), None)),
            patch.object(module, "MCPClientProvider", return_value=provider) as provider_cls,
        ):
            await registry.warmup()

        provider_cls.assert_called_once_with(
            name="filesystem", command="python", server_script="server.py"
        )
        provider.initialize.assert_awaited_once()
        assert registry.providers == [provider]

    @pytest.mark.asyncio
    async def test_ignores_invalid_server_definitions(self, tmp_path):
        registry = MCPClientRegistry()
        config_dir = tmp_path / "Config"
        config_dir.mkdir()
        (config_dir / "mcp_config.json").write_text(
            json.dumps(
                {
                    "mcpServers": [
                        "invalid",
                        {"multiple": {}, "keys": {}},
                        {"missing-command": {"script": "server.py"}},
                        {"missing-script": {"command": "python"}},
                        {"invalid-settings": "not-a-dict"},
                    ]
                }
            )
        )

        with (
            patch.object(module, "PATH", (str(tmp_path), None)),
            patch.object(module, "MCPClientProvider") as provider_cls,
        ):
            await registry.warmup()

        provider_cls.assert_not_called()
        assert not registry.providers

    @pytest.mark.asyncio
    async def test_raises_for_invalid_json(self, tmp_path):
        registry = MCPClientRegistry()
        config_dir = tmp_path / "Config"
        config_dir.mkdir()
        (config_dir / "mcp_config.json").write_text("{invalid")

        with (
            patch.object(module, "PATH", (str(tmp_path), None)),
            pytest.raises(json.JSONDecodeError),
        ):
            await registry.warmup()

    @pytest.mark.asyncio
    async def test_ignores_non_list_server_collection(self, tmp_path):
        registry = MCPClientRegistry()
        config_dir = tmp_path / "Config"
        config_dir.mkdir()
        (config_dir / "mcp_config.json").write_text(json.dumps({"mcpServers": {}}))

        with (
            patch.object(module, "PATH", (str(tmp_path), None)),
            patch.object(module, "ErrorHandler") as handler,
        ):
            await registry.warmup()

        handler.return_value.register.assert_called_once()
        assert not registry.providers

    @pytest.mark.asyncio
    async def test_replaces_registry_contents_on_warmup(self, tmp_path):
        registry = MCPClientRegistry()
        old_provider = MagicMock()
        registry.register(old_provider)

        config_dir = tmp_path / "Config"
        config_dir.mkdir()
        (config_dir / "mcp_config.json").write_text(json.dumps({"mcpServers": []}))

        with patch.object(module, "PATH", (str(tmp_path), None)):
            await registry.warmup()

        assert not registry.providers


class TestMCPClientProviderContentFallback:
    @pytest.mark.asyncio
    async def test_call_tool_uses_text_content_when_structured_content_is_missing(self, provider):
        response = SimpleNamespace(
            structured_content=None,
            content=[SimpleNamespace(text="first"), SimpleNamespace(text="second")],
        )

        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.call_tool = AsyncMock(return_value=response)

        with (
            patch.object(module, "Client", return_value=client),
            patch.object(module, "stdio_client"),
        ):
            result = await provider.call_tool("filesystem_read_file", {"path": "/tmp/file.txt"})

        parsed = json.loads(result)

        assert parsed["content"] == "first\nsecond"

    @pytest.mark.asyncio
    async def test_call_tool_uses_stdio_client(self, provider):
        response = SimpleNamespace(structured_content={"result": "ok"}, content=None)

        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.call_tool = AsyncMock(return_value=response)

        with (
            patch.object(module, "Client", return_value=client),
            patch.object(module, "stdio_client") as stdio_client,
        ):
            await provider.call_tool("filesystem_read_file", {})

        stdio_client.assert_called_once_with(provider._server_params)
