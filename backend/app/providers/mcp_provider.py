import asyncio
import concurrent.futures
import contextlib
import inspect
import json
import logging
import os
import re
import threading
import time
import traceback
from typing import Any

from config import PATH
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)

DEFAULT_MCP_TIMEOUT = 30.0
_SERVER_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")

_mcp_loop: asyncio.AbstractEventLoop | None = None
_mcp_loop_thread: threading.Thread | None = None
_mcp_loop_lock = threading.Lock()


def _get_mcp_loop() -> asyncio.AbstractEventLoop:
    """Return the shared event loop used to keep MCP sessions alive."""
    global _mcp_loop, _mcp_loop_thread

    with _mcp_loop_lock:
        if _mcp_loop is None or not _mcp_loop.is_running():
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=loop.run_forever,
                name="cognium-mcp",
                daemon=True,
            )
            thread.start()
            _mcp_loop = loop
            _mcp_loop_thread = thread

        return _mcp_loop


async def _await_on_mcp_loop(coro):
    """Run a coroutine on the shared MCP loop and await it from any loop."""
    current = asyncio.get_running_loop()
    mcp_loop = _get_mcp_loop()

    if current is mcp_loop:
        return await coro

    future = asyncio.run_coroutine_threadsafe(coro, mcp_loop)

    return await asyncio.wrap_future(future)


def _submit_to_mcp_loop(coro) -> concurrent.futures.Future:
    return asyncio.run_coroutine_threadsafe(coro, _get_mcp_loop())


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
        server_script: str = "",
        timeout: float | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("MCP server name is required")

        if not _SERVER_NAME_PATTERN.match(name):
            raise ValueError("MCP server name must match [A-Za-z0-9_-]+")

        if not isinstance(command, str) or not command.strip():
            raise ValueError("MCP server command is required")

        if server_script is None:
            server_script = ""

        if not isinstance(server_script, str):
            raise ValueError("MCP server script must be a string")

        script_args = [server_script] if server_script.strip() else []

        extra_args = args or []

        if not isinstance(extra_args, list) or not all(
            isinstance(arg, str) and arg for arg in extra_args
        ):
            raise ValueError("MCP server args must be a list of strings")

        if not script_args and not extra_args:
            raise ValueError("MCP server script or args is required")

        if env is not None and (
            not isinstance(env, dict)
            or not all(
                isinstance(key, str) and isinstance(value, str) for key, value in env.items()
            )
        ):
            raise ValueError("MCP server env must map strings to strings")

        if cwd is not None and (not isinstance(cwd, str) or not cwd.strip()):
            raise ValueError("MCP server cwd must be a non-empty string")

        self._tools: Any = None
        self._timeout = _mcp_timeout() if timeout is None else timeout
        self._server_params = StdioServerParameters(
            command=command,
            args=script_args + extra_args,
            env=env,
            cwd=cwd,
        )
        self._server_name = name
        self._client: Any = None
        self._client_stack: contextlib.AsyncExitStack | None = None
        self._session_lock: asyncio.Lock | None = None

    def _get_session_lock(self) -> asyncio.Lock:
        if self._session_lock is None:
            self._session_lock = asyncio.Lock()

        return self._session_lock

    async def _ensure_connected(self):
        """Open a persistent MCP client session if one is not active."""
        async with self._get_session_lock():
            if self._client is not None:
                return self._client

            stack = contextlib.AsyncExitStack()

            try:
                client = await stack.enter_async_context(
                    Client(
                        stdio_client(self._server_params),
                        read_timeout_seconds=self._timeout,
                    )
                )
            except Exception:
                await stack.aclose()
                raise

            self._client_stack = stack
            self._client = client

            return client

    async def _disconnect(self) -> None:
        async with self._get_session_lock():
            stack = self._client_stack
            self._client_stack = None
            self._client = None

        if stack is not None:
            with contextlib.suppress(Exception):
                await stack.aclose()

    async def _initialize_coro(self):
        try:
            client = await self._ensure_connected()
            self._tools = await asyncio.wait_for(
                client.list_tools(),
                timeout=self._timeout,
            )
        except Exception:
            await self._disconnect()
            raise

    async def initialize(self):
        return await _await_on_mcp_loop(self._initialize_coro())

    async def close(self) -> None:
        await _await_on_mcp_loop(self._disconnect())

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

    async def _call_tool_coro(self, tool_name: str, tool_args: dict):
        prefix = f"{self._server_name}_"

        real_name = tool_name[len(prefix) :] if tool_name.startswith(prefix) else tool_name

        client = await self._ensure_connected()

        try:
            return await asyncio.wait_for(
                client.call_tool(
                    real_name,
                    tool_args,
                    read_timeout_seconds=self._timeout,
                ),
                timeout=self._timeout,
            )
        except Exception:
            # Drop the broken session so the next call reconnects cleanly.
            await self._disconnect()
            raise

    async def call_tool(self, tool_name: str, tool_args: dict):
        t_init = time.perf_counter()

        response = await _await_on_mcp_loop(self._call_tool_coro(tool_name, tool_args))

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

            content = "\n".join(text_parts)

        return json.dumps(
            {
                "metadata": {"latency": time.perf_counter() - t_init},
                "content": content,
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

        old_providers = list(self._providers)
        new_providers = []

        for server in servers:
            invalid_reason = None
            server_name = ""

            if not isinstance(server, dict) or len(server) != 1:
                invalid_reason = "server entry must be an object with a single server name"
            else:
                server_name, settings = next(iter(server.items()))

                if not isinstance(server_name, str) or not server_name.strip():
                    invalid_reason = "server name must be a non-empty string"
                elif not _SERVER_NAME_PATTERN.match(server_name):
                    invalid_reason = "server name must match [A-Za-z0-9_-]+"
                elif not isinstance(settings, dict):
                    invalid_reason = "server settings must be an object"
                else:
                    command = settings.get("command")
                    script = settings.get("script")
                    args = settings.get("args")
                    env = settings.get("env")
                    cwd = settings.get("cwd")

                    has_script = isinstance(script, str) and bool(script.strip())

                    if set(settings) - {"command", "script", "args", "env", "cwd"}:
                        invalid_reason = "unsupported server settings"

                    elif not isinstance(command, str) or not command.strip():
                        invalid_reason = "server command is required"

                    elif script is not None and not isinstance(script, str):
                        invalid_reason = "server script must be a string"

                    elif args is not None and (
                        not isinstance(args, list)
                        or not all(isinstance(arg, str) and arg for arg in args)
                    ):
                        invalid_reason = "server args must be a list of strings"

                    elif not has_script and not (isinstance(args, list) and args):
                        invalid_reason = "server script or args is required"

                    elif env is not None and (
                        not isinstance(env, dict)
                        or not all(
                            isinstance(key, str) and isinstance(value, str)
                            for key, value in env.items()
                        )
                    ):
                        invalid_reason = "server env must map strings to strings"

                    elif cwd is not None and (not isinstance(cwd, str) or not cwd.strip()):
                        invalid_reason = "server cwd must be a non-empty string"

            if invalid_reason is not None:
                ErrorHandler().register(
                    category=ErrorCategory.INTERNAL,
                    severity=ErrorSeverity.WARNING,
                    code="MCP_SERVER_CONFIG_ERROR",
                    detail=f"Skipped MCP server '{server_name}': {invalid_reason}",
                    description="Skipped invalid MCP server definition.",
                    source="mcp_client",
                    traceback=traceback.format_exc(),
                )

                continue

            if not isinstance(command, str):
                continue

            provider = MCPClientProvider(
                name=server_name,
                command=command,
                server_script=script or "",
                timeout=_mcp_timeout(),
                args=list(args) if isinstance(args, list) else [],
                env=dict(env) if isinstance(env, dict) else None,
                cwd=cwd if isinstance(cwd, str) else None,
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

        for provider in old_providers:
            close = getattr(provider, "close", None)

            if not callable(close):
                continue

            try:
                result = close()

                if inspect.isawaitable(result):
                    await result
            except Exception as err:
                logger.debug(
                    "Failed to close MCP provider %s: %s",
                    getattr(provider, "name", "unknown"),
                    err,
                )
