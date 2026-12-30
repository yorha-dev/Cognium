import asyncio
import json
import os
import time
import traceback
from typing import Any

from config import PATH
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

DEFAULT_MCP_TIMEOUT = 30.0


def _mcp_timeout() -> float:
    try:
        timeout = float(os.getenv("MCP_TIMEOUT", str(DEFAULT_MCP_TIMEOUT)))
    except (TypeError, ValueError):
        return DEFAULT_MCP_TIMEOUT

    return timeout if timeout > 0 else DEFAULT_MCP_TIMEOUT


class MCPClientProvider:
    def __init__(
        self,
        name: str,
        command: str,
        server_script: str,
        timeout: float | None = None,
    ):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("MCP server name is required")

        if not isinstance(command, str) or not command.strip():
            raise ValueError("MCP server command is required")

        if not isinstance(server_script, str) or not server_script.strip():
            raise ValueError("MCP server script is required")

        self._tools: Any = None
        self._timeout = _mcp_timeout() if timeout is None else timeout
        self._server_params = StdioServerParameters(
            command=command,
            args=[server_script],
        )
        self._server_name = name

    async def initialize(self):
        async with Client(
            stdio_client(self._server_params),
            read_timeout_seconds=self._timeout,
        ) as client:
            self._tools = await asyncio.wait_for(
                client.list_tools(),
                timeout=self._timeout,
            )

    @property
    def server_name(self) -> str:
        return self._server_name

    @property
    def tools(self):
        if self._tools is None:
            return None

        return [f"{self._server_name}_{tool.name}" for tool in self._tools.tools]

    @property
    def get_use_schema(self) -> list[dict]:
        if self._tools is None:
            return []

        schemas = []

        for tool in self._tools.tools:
            input_schema = tool.input_schema or {}

            parameters = {
                "type": input_schema.get("type", "object"),
                "properties": input_schema.get("properties") or {},
            }

            if "required" in input_schema:
                parameters["required"] = input_schema["required"]

            if "additionalProperties" in input_schema:
                parameters["additionalProperties"] = input_schema["additionalProperties"]

            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": f"{self._server_name}_{tool.name}",
                        "description": tool.description,
                        "parameters": parameters,
                    },
                }
            )

        return schemas

    async def call_tool(self, tool_name: str, tool_args: dict):
        t_init = time.perf_counter()

        prefix = f"{self._server_name}_"

        real_name = tool_name[len(prefix) :] if tool_name.startswith(prefix) else tool_name

        async with Client(
            stdio_client(self._server_params),
            read_timeout_seconds=self._timeout,
        ) as client:
            response = await asyncio.wait_for(
                client.call_tool(
                    real_name,
                    tool_args,
                    read_timeout_seconds=self._timeout,
                ),
                timeout=self._timeout,
            )

        if getattr(response, "is_error", False):
            raise RuntimeError(f"MCP tool '{tool_name}' returned an error")

        content = getattr(response, "structured_content", None)

        if content is None:
            raw_content = getattr(response, "content", None) or []
            text_parts = []

            for item in raw_content:
                text = getattr(item, "text", None)

                if text is not None:
                    text_parts.append(str(text))

            content = {"result": "\n".join(text_parts)}
        elif not isinstance(content, dict):
            content = {"result": content}

        return json.dumps(
            {
                "metadata": {"latency": time.perf_counter() - t_init},
                "content": content.get("result"),
            }
        )


class MCPClientRegistry:
    _instance = None
    _providers: list[MCPClientProvider] = []

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def register(self, provider: MCPClientProvider) -> None:
        self._providers.append(provider)

    @property
    def providers(self) -> list[MCPClientProvider]:
        return self._providers

    @staticmethod
    def _load_config(config_path: str) -> dict:
        try:
            os.makedirs(os.path.dirname(config_path), exist_ok=True)

            if not os.path.exists(config_path):
                with open(config_path, "w", encoding="utf-8") as file:
                    json.dump({"mcpServers": []}, file, indent=4)

            with open(config_path, encoding="utf-8") as file:
                config = json.load(file)

            if not isinstance(config, dict):
                raise ValueError("MCP config must be a JSON object")

            return config
        except (OSError, ValueError, json.JSONDecodeError) as err:
            ErrorHandler().register(
                category=ErrorCategory.INTERNAL,
                severity=ErrorSeverity.ERROR,
                code="MCP_CONFIG_ERROR",
                detail=str(err),
                description="Failed to load MCP configuration; MCP disabled.",
                source="mcp_client",
                traceback=traceback.format_exc(),
            )

            return {"mcpServers": []}

    async def warmup(self) -> None:
        config_path = os.path.join(
            PATH[0] if PATH[0] else PATH[1],
            "Config",
            "mcp_config.json",
        )

        config = self._load_config(config_path)
        servers = config.get("mcpServers", [])

        if not isinstance(servers, list):
            ErrorHandler().register(
                category=ErrorCategory.INTERNAL,
                severity=ErrorSeverity.ERROR,
                code="FILE_STRUCTURE_ERROR",
                detail="'mcpServers' must be a list",
                description="'mcpServers' must be a list.",
                source="mcp_client",
                traceback=traceback.format_exc(),
            )

            return

        new_providers = []

        for server in servers:
            if not isinstance(server, dict) or len(server) != 1:
                continue

            server_name, settings = next(iter(server.items()))

            if not isinstance(settings, dict):
                continue

            command = settings.get("command")
            script = settings.get("script")

            if (
                not isinstance(command, str)
                or not isinstance(script, str)
                or not command.strip()
                or not script.strip()
            ):
                continue

            provider = MCPClientProvider(
                name=server_name,
                command=command,
                server_script=script,
                timeout=_mcp_timeout(),
            )

            try:
                await provider.initialize()
            except Exception as err:
                ErrorHandler().register(
                    category=ErrorCategory.INTERNAL,
                    severity=ErrorSeverity.ERROR,
                    code="MCP_INIT_ERROR",
                    detail=str(err),
                    description=f"Failed to initialize MCP server '{server_name}'.",
                    source="mcp_client",
                    traceback=traceback.format_exc(),
                )

                continue

            new_providers.append(provider)

        self._providers = new_providers
