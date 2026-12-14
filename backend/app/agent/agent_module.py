from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import asyncio
import json
import traceback

from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from providers import AIProvider, AIRegistry, MCPClientRegistry, ToolRegistry

from .memory_module import AgentMemory


MAX_REPETITIONS = 8


class AgentStatus(Enum):
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'
    CANCELED = 'canceled'


@dataclass
class AgentResponse:
    content: str
    attachments: list[dict[str, str]] = field(default_factory=list)


class DecissorResponse:
    _tool_name = ''
    _parameters = {}

    def __init__(self, content: str):
        try:
            obj = json.loads(content)

            if obj.get('tool_name'):
                self._tool_name = obj['tool_name']

            if obj.get('parameters'):
                self._parameters = obj['parameters']
            elif obj.get('params'):
                self._parameters = obj['params']
            elif obj.get('tool_args'):
                self._parameters = obj['tool_args']
            elif obj.get('tool_input'):
                self._parameters = obj['tool_input']

        except json.JSONDecodeError as err:
            raise err

    @property
    def tool_name(self):
        return self._tool_name

    @property
    def parameters(self):
        return self._parameters

    def to_map(self):
        return {
            'tool_name': self._tool_name,
            'parameters': self._parameters
        }


@dataclass
class AgentState:
    messages: list[dict[str, Any]] = field(default_factory=list)

    status: Any | None = AgentStatus.RUNNING
    iteration: int = 0


class AgentExcutor:
    def __init__(self):
        self.state = AgentState()
        self.provider = AIRegistry().get('llamacpp')
        self.tools = ToolRegistry()
        self.memory = AgentMemory(self.provider)
        self.mcp_registry = MCPClientRegistry()

    def decide(self, model_name, **cfg):
        ctx = [{
            'role': 'system',
            'content': """
            You are the decision component of an autonomous agent.
            You are not expected to perform tool operations yourself.
            Your job is to decide which available tool should perform the operation.
            Never refuse an operation merely because you cannot directly access the underlying resource.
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
            """
        }]

        if self.state.messages and self.state.messages[0].get("role") == "system":
            ctx.extend(self.state.messages[1:])
        else:
            ctx.extend(self.state.messages)

        tool_list = [tool[1].get_use_schema for tool in self.tools.tools]

        for mcp in self.mcp_registry.providers:
            tool_list.extend(mcp.get_use_schema)

        tool_list.append({
            "type": "function",
            "function": {
                "name": 'answer',
                "description": (
                    "Use this when you want to make the final answer."
                    "This function don't need to have any params."
                ),
                "parameters": None
            }
        })

        tool_list.append({
            "type": "function",
            "function": {
                "name": 'memory_retrieval',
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
                            )
                        }
                    }
                },
                "required": [
                    "query"
                ]
            }
        })

        decision = self.provider.generate(
            model_name=model_name,
            messages=ctx,
            tools=tool_list,
            tool_choice='auto',
            response_format={"type": "json_object"},
            stream=False,
            **cfg
        )

        return decision

    def answer(self, provider: AIProvider, **cfg):
        return provider.generate(**cfg)

    def exec_tool(self, tool_name, **params):
        for mcp in self.mcp_registry.providers:
            if mcp.server_name in tool_name:
                return asyncio.run(mcp.call_tool(tool_name, params))

        tool = self.tools.get(tool_name)
        if isinstance(tool, str):
            return None

        return tool.exec(**params)

    def process(self, model_name: str, ctx, **cfg):
        att_names = []

        self.state.messages = ctx
        self.state.status = AgentStatus.RUNNING

        try:
            self.memory.decide_to_memorize(self.state.messages, model_name, **cfg)
        except Exception as err:
            ErrorHandler().register(
                category=ErrorCategory.INFERENCE,
                severity=ErrorSeverity.ERROR,
                code="INFERENCE_ERROR",
                detail=str(err),
                description='An error has occurred on memory module.',
                source="decide_to_memoryze",
                traceback=traceback.format_exception(err)
            )

            print(f'\n\033[91m[MEMORY MODULE]\033[0m Error: {err}\n')

        while self.state.status == AgentStatus.RUNNING:
            if self.state.iteration == MAX_REPETITIONS:
                self.state.status = AgentStatus.COMPLETED
                break

            try:
                decision = self.decide(model_name, **cfg)
                print(f"\033[92m[AGENT]\033[0m {decision.content['content']}")

                py_obj = DecissorResponse(decision.content['content'])

                if py_obj.tool_name in ('', 'answer'):
                    self.state.status = AgentStatus.COMPLETED

                # Execute called tools
                elif py_obj.tool_name:
                    tool_name = py_obj.tool_name
                    tool_args = py_obj.parameters

                    self.state.messages.append(decision.content)

                    # Execute pseudo-tools here
                    if tool_name == 'memory_retrieval':
                        tool_response = self.memory.memory_retrieval(**tool_args)
                    else:
                        tool_response = self.exec_tool(
                            tool_name=tool_name,
                            **tool_args
                        )

                    # Change JSON format to string
                    tool_content = json.loads(tool_response).get('content')

                    if tool_response:
                        if tool_name == 'generate_image':
                            att_names.append({
                                'name': tool_content['image_name']
                            })

                        # Add tool response class to handle diferent templates
                        self.state.messages.append({
                            'role': 'assistant',
                            'content': f'Tool response: {tool_content}'
                        })

            except Exception as err:
                ErrorHandler().register(
                category=ErrorCategory.INFERENCE,
                severity=ErrorSeverity.ERROR,
                code="GENERATION_ERROR",
                detail=str(err),
                description='An error has occurred on inference.',
                source="agent",
                traceback=traceback.format_exception(err)
            )

                print(f'\n\033[91m[AGENT]\033[0m Error: {err}\n')

                self.state.status = AgentStatus.FAILED
                self.state.messages.append({
                    'role': 'assistant',
                    'content': f'error:\n{err}'
                })

            self.state.iteration += 1

        # Returns the final model answer
        if self.state.status in (AgentStatus.COMPLETED, AgentStatus.FAILED):
            self.state.iteration = 0

            generator = self.answer(
                self.provider,
                model_name=model_name,
                messages=self.state.messages,
                **cfg
            )

            for chunk in generator:
                if chunk.metadata and chunk.metadata.get('finish_reason') == 'stop':
                    return

                if chunk.content:
                    yield AgentResponse(
                        content=chunk.content,
                        attachments=att_names
                    )
