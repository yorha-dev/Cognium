import asyncio
import json
import logging
import threading
import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import uuid4

from config import check_cfg_file
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from providers import AIProvider, AIRegistry, MCPClientRegistry, ToolRegistry

from .memory_module import AgentMemory

logger = logging.getLogger(__name__)

MAX_REPETITIONS = 8
MAX_TOOL_TRACE_CHARS = 2000
MAX_TOOL_TRACE_RESULT_CHARS = 300


class AgentStatus(Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


@dataclass
class AgentResponse:
    content: str
    attachments: list[dict[str, str]] = field(default_factory=list)
    progress: dict[str, Any] | None = None


class DecissorResponse:
    def __init__(self, content: str):
        self._tool_name = ""
        self._parameters = {}

        try:
            obj = json.loads(content)
        except json.JSONDecodeError as err:
            raise err

        if not isinstance(obj, dict):
            raise ValueError("Agent decision must be a JSON object")

        tool_name = obj.get("tool_name")

        if tool_name is not None:
            if not isinstance(tool_name, str):
                raise ValueError("Agent decision tool_name must be a string")

            self._tool_name = tool_name

        for key in ("parameters", "params", "tool_args", "tool_input"):
            parameters = obj.get(key)

            if parameters is not None:
                if not isinstance(parameters, dict):
                    raise ValueError(f"Agent decision {key} must be a JSON object")

                self._parameters = parameters
                break

    @property
    def tool_name(self):
        return self._tool_name

    @property
    def parameters(self):
        return self._parameters

    def to_map(self):
        return {"tool_name": self._tool_name, "parameters": self._parameters}


@dataclass
class AgentState:
    messages: list[dict[str, Any]] = field(default_factory=list)

    status: Any | None = AgentStatus.RUNNING
    iteration: int = 0
    tool_trace: str = ""


def resolve_text_provider_name() -> str:
    provider_name = check_cfg_file().get("llm_provider", "llamacpp")

    if not isinstance(provider_name, str) or not provider_name.strip():
        return "llamacpp"

    return provider_name.strip()


class AgentExcutor:
    def __init__(self):
        self.state = AgentState()
        self.provider = AIRegistry().get(resolve_text_provider_name())

        if self.provider is None:
            raise RuntimeError("Text model provider is not registered")

        self.tools = ToolRegistry()
        self.memory = AgentMemory(self.provider)
        self.mcp_registry = MCPClientRegistry()

    def decide(self, model_name, **cfg):
        ctx = [
            {
                "role": "system",
                "content": """
            You are the decision component of an autonomous agent.
            You are not expected to perform tool operations yourself.
            Your job is to decide which available tool should perform the operation.
            Never refuse an operation merely because you cannot directly
            access the underlying resource.
            First determine whether an available tool can perform it.
            You must select EXACTLY ONE action per turn.
            Return only one JSON object:
            {
                "tool_name": "<tool_name>",
                "parameters": {...}
            }
            If the task is complete, use:
            {
                "tool_name": "answer",
                "parameters": {}
            }
            """,
            }
        ]

        if self.state.messages and self.state.messages[0].get("role") == "system":
            ctx.extend(self.state.messages[1:])
        else:
            ctx.extend(self.state.messages)

        tool_list = [tool[1].get_use_schema for tool in self.tools.tools]

        for mcp in self.mcp_registry.providers:
            tool_list.extend(mcp.get_use_schema)

        tool_list.append(
            {
                "type": "function",
                "function": {
                    "name": "answer",
                    "description": (
                        "Use this when you want to make the final answer."
                        "This function don't need to have any params."
                    ),
                    "parameters": None,
                },
            }
        )

        if cfg.get("memory_enabled", False):
            tool_list.append(
                {
                    "type": "function",
                    "function": {
                        "name": "memory_retrieval",
                        "description": (
                            "Retrieve relevant long-term memories. "
                            "Use this to retrieve user information, preferences, "
                            "projects, goals, and other persistent context."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": (
                                        "A semantic query describing the information "
                                        "you want to retrieve from long-term memory."
                                    ),
                                }
                            },
                        },
                        "required": ["query"],
                    },
                }
            )

        provider = self.provider

        if provider is None:
            raise RuntimeError("Text model provider is not registered")

        decision = provider.generate(
            model_name=model_name,
            messages=ctx,
            tools=tool_list,
            tool_choice="auto",
            response_format={"type": "json_object"},
            stream=False,
            **cfg,
        )

        return decision

    def answer(self, provider: AIProvider, **cfg):
        return provider.generate(**cfg)

    def exec_tool(self, tool_name, cancel_event=None, **params):
        if not isinstance(tool_name, str) or not tool_name.strip():
            return json.dumps({"metadata": {}, "content": "Error: invalid tool name."})

        if cancel_event is not None and cancel_event.is_set():
            return json.dumps(
                {
                    "metadata": {"tool": tool_name, "canceled": True},
                    "content": "Tool execution canceled.",
                }
            )

        matching = [
            mcp
            for mcp in self.mcp_registry.providers
            if isinstance(getattr(mcp, "server_name", None), str)
            and tool_name.startswith(f"{mcp.server_name}_")
        ]

        if matching:
            mcp = max(matching, key=lambda provider: len(provider.server_name))

            return asyncio.run(mcp.call_tool(tool_name, params))

        tool = self.tools.get(tool_name)

        if isinstance(tool, str):
            return json.dumps({"metadata": {}, "content": tool})

        if cancel_event is not None:
            return tool.exec(cancel_event=cancel_event, **params)

        return tool.exec(**params)

    @staticmethod
    def _parse_tool_response(tool_response):
        if isinstance(tool_response, dict):
            response = tool_response
        elif isinstance(tool_response, str):
            try:
                response = json.loads(tool_response)
            except json.JSONDecodeError:
                return tool_response, {}
        else:
            raise ValueError("Tool response must be JSON or text")

        if not isinstance(response, dict):
            raise ValueError("Tool response JSON must be an object")

        metadata = response.get("metadata")

        if not isinstance(metadata, dict):
            metadata = {}

        return response.get("content"), metadata

    @staticmethod
    def _tool_response_content(tool_response):
        content, _ = AgentExcutor._parse_tool_response(tool_response)

        return content

    def process(self, model_name: str, ctx, cancel_event: threading.Event | None = None, **cfg):
        att_names = []

        self.state.messages = ctx
        self.state.status = AgentStatus.RUNNING
        self.state.iteration = 0
        self.state.tool_trace = ""

        memory_enabled = bool(cfg.get("memory_enabled", False))

        try:
            max_tool_response_chars = int(cfg.get("max_tool_response_chars", 4000))
        except (TypeError, ValueError):
            max_tool_response_chars = 4000

        max_tool_response_chars = max(100, max_tool_response_chars)

        try:
            max_iterations = int(cfg.get("max_agent_iterations", MAX_REPETITIONS))
        except (TypeError, ValueError):
            max_iterations = MAX_REPETITIONS

        max_iterations = max(1, max_iterations)

        while self.state.status == AgentStatus.RUNNING:
            if cancel_event is not None and cancel_event.is_set():
                self.state.status = AgentStatus.CANCELED
                break

            if self.state.iteration >= max_iterations:
                self.state.messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Iteration budget exhausted. You cannot call any more tools. "
                            "Provide the best final answer now using the information gathered."
                        ),
                    }
                )
                self.state.status = AgentStatus.COMPLETED
                break

            try:
                decision = self.decide(model_name, **cfg)

                if cancel_event is not None and cancel_event.is_set():
                    self.state.status = AgentStatus.CANCELED
                    break

                decision_content = decision.content if hasattr(decision, "content") else decision

                if not isinstance(decision_content, dict):
                    raise ValueError("Agent decision content must be an object")

                logger.debug(
                    "agent decision iteration=%s content=%s",
                    self.state.iteration,
                    decision_content.get("content"),
                )

                py_obj = DecissorResponse(decision_content["content"])

                if py_obj.tool_name in ("", "answer"):
                    self.state.status = AgentStatus.COMPLETED

                # Execute called tools
                elif py_obj.tool_name:
                    tool_name = py_obj.tool_name
                    tool_args = py_obj.parameters
                    call_id = f"call_{uuid4().hex}"

                    assistant_message = dict(decision_content)
                    assistant_message["role"] = "assistant"
                    assistant_message["tool_calls"] = [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(tool_args, ensure_ascii=False),
                            },
                        }
                    ]
                    self.state.messages.append(assistant_message)

                    if cancel_event is not None and cancel_event.is_set():
                        self.state.status = AgentStatus.CANCELED
                        break

                    yield AgentResponse(
                        content="",
                        progress={
                            "stage": "tool",
                            "tool": tool_name,
                            "iteration": self.state.iteration + 1,
                            "max_iterations": max_iterations,
                        },
                    )

                    # Execute pseudo-tools here
                    tool_started = time.perf_counter()

                    try:
                        if tool_name == "memory_retrieval":
                            if memory_enabled:
                                tool_response = self.memory.memory_retrieval(**tool_args)
                            else:
                                tool_response = json.dumps(
                                    {
                                        "metadata": {},
                                        "content": "Long-term memory is disabled.",
                                    }
                                )
                        elif cancel_event is not None:
                            tool_response = self.exec_tool(
                                tool_name=tool_name,
                                cancel_event=cancel_event,
                                **tool_args,
                            )
                        else:
                            tool_response = self.exec_tool(tool_name=tool_name, **tool_args)
                    except Exception as err:
                        ErrorHandler().register(
                            category=ErrorCategory.INFERENCE,
                            severity=ErrorSeverity.ERROR,
                            code="TOOL_EXECUTION_ERROR",
                            detail=str(err),
                            description=f"Tool '{tool_name}' execution failed.",
                            source="agent",
                            traceback=traceback.format_exception(err),
                        )

                        tool_response = json.dumps(
                            {
                                "metadata": {"tool": tool_name, "error": True},
                                "content": f"Tool '{tool_name}' failed: {err}",
                            }
                        )

                    logger.info(
                        "agent tool=%s iteration=%s duration_ms=%.1f",
                        tool_name,
                        self.state.iteration,
                        (time.perf_counter() - tool_started) * 1000,
                    )

                    tool_content, tool_metadata = self._parse_tool_response(tool_response)
                    attachments = tool_metadata.get("attachments")

                    if isinstance(attachments, list):
                        for attachment in attachments:
                            if (
                                isinstance(attachment, dict)
                                and isinstance(attachment.get("name"), str)
                                and attachment["name"].strip()
                            ):
                                att_names.append({"name": attachment["name"]})

                    if isinstance(tool_content, (dict, list)):
                        tool_response_text = json.dumps(tool_content, ensure_ascii=False)
                    elif tool_content is None:
                        tool_response_text = ""
                    else:
                        tool_response_text = str(tool_content)

                    # Long outputs are truncated to protect the context window.
                    if len(tool_response_text) > max_tool_response_chars:
                        tool_response_text = (
                            tool_response_text[:max_tool_response_chars] + "... [truncated]"
                        )

                    # Always feed the tool outcome back to the model, even when empty,
                    # so it does not repeat the same call indefinitely.
                    self.state.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": tool_name,
                            "content": tool_response_text,
                        }
                    )

                    self._append_tool_trace(tool_name, tool_args, tool_response_text)

            except Exception as err:
                ErrorHandler().register(
                    category=ErrorCategory.INFERENCE,
                    severity=ErrorSeverity.ERROR,
                    code="GENERATION_ERROR",
                    detail=str(err),
                    description="An error has occurred on inference.",
                    source="agent",
                    traceback=traceback.format_exception(err),
                )

                logger.error("agent iteration failed: %s", err)

                self.state.status = AgentStatus.FAILED
                self.state.messages.append({"role": "assistant", "content": f"error:\n{err}"})

            self.state.iteration += 1

        # Returns the final model answer
        if self.state.status in (AgentStatus.COMPLETED, AgentStatus.FAILED):
            self.state.iteration = 0

            provider = self.provider

            if provider is None:
                raise RuntimeError("Text model provider is not registered")

            try:
                generator = self.answer(
                    provider, model_name=model_name, messages=self.state.messages, **cfg
                )

                for chunk in generator:
                    if chunk.content:
                        yield AgentResponse(content=chunk.content, attachments=list(att_names))

                    if chunk.metadata and chunk.metadata.get("finish_reason") == "stop":
                        break
            except Exception as err:
                ErrorHandler().register(
                    category=ErrorCategory.INFERENCE,
                    severity=ErrorSeverity.ERROR,
                    code="GENERATION_ERROR",
                    detail=str(err),
                    description="An error has occurred on final answer generation.",
                    source="agent",
                    traceback=traceback.format_exception(err),
                )

                self.state.status = AgentStatus.FAILED

    def _append_tool_trace(self, tool_name: str, tool_args: dict, response: str) -> None:
        result = (
            response
            if len(response) <= MAX_TOOL_TRACE_RESULT_CHARS
            else (response[:MAX_TOOL_TRACE_RESULT_CHARS] + "...")
        )
        args = json.dumps(tool_args, ensure_ascii=False, sort_keys=True)
        entry = f"{tool_name}({args}) -> {result}"

        trace = f"{self.state.tool_trace}\n{entry}".strip()

        if len(trace) > MAX_TOOL_TRACE_CHARS:
            trace = trace[-MAX_TOOL_TRACE_CHARS:]

        self.state.tool_trace = trace

    def memorize_final_answer(self, model_name: str, final_answer: str, **cfg) -> None:
        if (
            not cfg.get("memory_enabled", False)
            or not final_answer
            or self.state.status != AgentStatus.COMPLETED
        ):
            return

        self.state.messages.append({"role": "assistant", "content": final_answer})

        try:
            self.memory.decide_to_memorize(
                self.state.messages,
                model_name,
                **cfg,
            )
        except Exception as err:
            ErrorHandler().register(
                category=ErrorCategory.INFERENCE,
                severity=ErrorSeverity.ERROR,
                code="INFERENCE_ERROR",
                detail=str(err),
                description="An error has occurred on memory module.",
                source="decide_to_memorize",
                traceback=traceback.format_exception(err),
            )

            logger.error("memory module failed: %s", err)
