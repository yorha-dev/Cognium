import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from backend.app.agent import agent_module
from backend.app.agent.agent_module import (
    AgentExcutor,
    AgentResponse,
    AgentState,
    AgentStatus,
    DecissorResponse,
)

# Fixtures


@pytest.fixture
def provider():
    return MagicMock()


@pytest.fixture
def memory():
    return MagicMock()


@pytest.fixture
def tool_registry():
    return MagicMock()


@pytest.fixture
def mcp_registry():
    return MagicMock()


@pytest.fixture
def executor(provider, memory, tool_registry, mcp_registry):
    with (
        patch.object(agent_module, "AIRegistry") as ai_registry,
        patch.object(agent_module, "ToolRegistry") as tools,
        patch.object(agent_module, "MCPClientRegistry") as mcp,
        patch.object(agent_module, "AgentMemory", return_value=memory),
    ):
        ai_registry.return_value.get.return_value = provider
        tools.return_value = tool_registry
        mcp.return_value = mcp_registry

        instance = AgentExcutor()

        return instance


def test_executor_uses_configured_text_provider(provider, memory, tool_registry, mcp_registry):
    with (
        patch.object(agent_module, "AIRegistry") as ai_registry,
        patch.object(agent_module, "ToolRegistry"),
        patch.object(agent_module, "MCPClientRegistry"),
        patch.object(agent_module, "AgentMemory", return_value=memory),
        patch.object(agent_module, "check_cfg_file", return_value={"llm_provider": "openai"}),
    ):
        ai_registry.return_value.get.return_value = provider

        executor = AgentExcutor()

    assert executor.provider is provider
    ai_registry.return_value.get.assert_called_once_with("openai")


@pytest.fixture
def inference_response():
    return SimpleNamespace(
        content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
    )


@pytest.fixture
def final_chunks():
    return [
        SimpleNamespace(content="Final ", metadata={}),
        SimpleNamespace(content="answer.", metadata={}),
        SimpleNamespace(content="", metadata={"finish_reason": "stop"}),
    ]


# AgentResponse


class TestAgentResponse:
    def test_create_response(self):
        response = AgentResponse(content="Hello")

        assert response.content == "Hello"
        assert not response.attachments

    def test_create_response_with_attachments(self):
        attachments = [{"name": "image.png"}]

        response = AgentResponse(content="Generated image", attachments=attachments)

        assert response.content == "Generated image"
        assert response.attachments == attachments

    def test_default_attachments_are_independent(self):
        first = AgentResponse(content="First")
        second = AgentResponse(content="Second")

        first.attachments.append({"name": "test.png"})

        assert not second.attachments


# AgentState


class TestAgentState:
    def test_default_state(self):
        state = AgentState()

        assert state.messages == []
        assert state.status == AgentStatus.RUNNING
        assert state.iteration == 0

    def test_custom_state(self):
        """Test state modification"""
        messages = [{"role": "user", "content": "Hello"}]

        state = AgentState(messages=messages, status=AgentStatus.COMPLETED, iteration=3)

        assert state.messages == messages
        assert state.status == AgentStatus.COMPLETED
        assert state.iteration == 3

    def test_default_messages_are_independent(self):
        first = AgentState()
        second = AgentState()

        first.messages.append({"role": "user", "content": "Hello"})

        assert not second.messages


# DecissorResponse


class TestDecissorResponse:
    def test_parse_tool_name_and_parameters(self):
        content = json.dumps(
            {"tool_name": "rag", "parameters": {"query": "Test query", "top_k": 5}}
        )

        response = DecissorResponse(content)

        assert response.tool_name == "rag"
        assert response.parameters == {"query": "Test query", "top_k": 5}

    @pytest.mark.parametrize("parameter_key", ["parameters", "params", "tool_args", "tool_input"])
    def test_parse_parameter_aliases(self, parameter_key):
        parameters = {"query": "test"}

        content = json.dumps({"tool_name": "rag", parameter_key: parameters})

        response = DecissorResponse(content)

        assert response.parameters == parameters

    def test_parse_answer_action(self):
        content = json.dumps({"tool_name": "answer", "parameters": {}})

        response = DecissorResponse(content)

        assert response.tool_name == "answer"
        assert response.parameters == {}

    def test_parse_without_tool_name(self):
        response = DecissorResponse(json.dumps({"parameters": {"query": "test"}}))

        assert response.tool_name == ""

    def test_parse_without_parameters(self):
        response = DecissorResponse(json.dumps({"tool_name": "answer"}))

        assert response.tool_name == "answer"
        assert response.parameters == {}

    def test_invalid_json_raises_exception(self):
        with pytest.raises(json.JSONDecodeError):
            DecissorResponse("{invalid json}")

    def test_to_map(self):
        parameters = {"query": "test"}

        response = DecissorResponse(json.dumps({"tool_name": "rag", "parameters": parameters}))

        assert response.to_map() == {"tool_name": "rag", "parameters": parameters}


# AgentExecutor initializtion


class TestAgentExecutorInitialization:
    def test_initialization(self, executor, provider, memory):
        assert executor.provider is provider
        assert executor.memory is memory

        assert executor.state.status == AgentStatus.RUNNING
        assert executor.state.iteration == 0
        assert executor.state.messages == []

    def test_provider_selection(self, executor):
        assert executor.provider is not None


# AgentExecutor.decide()


class TestAgentExecutorDecide:
    def test_generate_decision(self, executor, provider):
        provider.generate.return_value = "decision"

        result = executor.decide(model_name="test-model", temperature=0.2)

        assert result == "decision"

        provider.generate.assert_called_once()

        kwargs = provider.generate.call_args.kwargs

        assert kwargs["model_name"] == "test-model"
        assert kwargs["tool_choice"] == "auto"
        assert kwargs["stream"] is False
        assert kwargs["response_format"] == {"type": "json_object"}
        assert kwargs["temperature"] == 0.2

    def test_decision_includes_system_message(self, executor, provider):
        executor.state.messages = [
            {"role": "system", "content": "system prompt (must not apear on decission ctx)"},
            {"role": "user", "content": "Hello"},
        ]

        executor.decide("test-model")

        messages = provider.generate.call_args.kwargs["messages"]

        assert len(messages) > 1
        assert messages[0]["role"] == "system"
        assert "(must not apear on decission ctx)" not in messages[0]["content"]

        assert messages[1] == {"role": "user", "content": "Hello"}

    def test_decision_includes_memory_retrieval(self, executor, provider):
        executor.decide("test-model", memory_enabled=True)

        tools = provider.generate.call_args.kwargs["tools"]

        tool_names = [tool["function"]["name"] for tool in tools]

        assert "memory_retrieval" in tool_names

    def test_decision_omits_memory_retrieval_when_disabled(self, executor, provider):
        executor.decide("test-model")

        tools = provider.generate.call_args.kwargs["tools"]

        tool_names = [tool["function"]["name"] for tool in tools]

        assert "memory_retrieval" not in tool_names

    def test_decision_includes_answer_tool(self, executor, provider):
        executor.decide("test-model")

        tools = provider.generate.call_args.kwargs["tools"]

        tool_names = [tool["function"]["name"] for tool in tools]

        assert "answer" in tool_names

    def test_decision_includes_registered_tools(self, executor, provider, tool_registry):
        registered_tool = {"type": "function", "function": {"name": "test_tool"}}

        tool_registry.tools = [("test_tool", SimpleNamespace(get_use_schema=registered_tool))]

        executor.decide("test-model")

        tools = provider.generate.call_args.kwargs["tools"]

        assert registered_tool in tools

    def test_decision_includes_mcp_tools(self, executor, provider, mcp_registry):
        mcp_registry.providers = [
            SimpleNamespace(get_use_schema=[{"type": "function", "function": {"name": "mcp_test"}}])
        ]

        executor.decide("test-model")

        tools = provider.generate.call_args.kwargs["tools"]

        tool_names = [tool["function"]["name"] for tool in tools]

        assert "mcp_test" in tool_names

    def test_provider_exception_is_propagated(self, executor, provider):
        provider.generate.side_effect = RuntimeError("Inference error")

        with pytest.raises(RuntimeError):
            executor.decide("test-model")


# AgentExecutor.answer()


class TestAgentExecutorAnswer:
    def test_answer_delegates_to_provider(self, executor):
        provider = MagicMock()
        provider.generate.return_value = "response"

        result = executor.answer(provider, model_name="test-model", messages=[])

        assert result == "response"

        provider.generate.assert_called_once_with(model_name="test-model", messages=[])


# AgentExecutor.exec_tool()


class TestAgentExecutorExecTool:
    def test_execute_local_tool(self, executor):
        tool = MagicMock()
        tool.exec.return_value = "result"

        executor.tools.get.return_value = tool

        result = executor.exec_tool("test_tool", query="hello")

        assert result == "result"

        tool.exec.assert_called_once_with(query="hello")

    def test_execute_nonexistent_tool(self, executor, tool_registry):
        tool_registry.get.return_value = "Tool not found"

        result = executor.exec_tool("unknown_tool")

        assert json.loads(result)["content"] == "Tool not found"

    def test_execute_mcp_tool(self, executor, mcp_registry):
        mcp_client = MagicMock()
        mcp_client.server_name = "filesystem"

        mcp_registry.providers = [mcp_client]

        expected = {"content": "file content"}

        with patch.object(agent_module.asyncio, "run", return_value=expected) as run:
            result = executor.exec_tool("filesystem_read_file", path="/tmp/test.txt")

        assert result == expected

        run.assert_called_once()

    def test_mcp_tool_receives_parameters(self, executor, mcp_registry):
        mcp_client = MagicMock()
        mcp_client.server_name = "filesystem"

        mcp_registry.providers = [mcp_client]

        with patch.object(agent_module.asyncio, "run"):
            executor.exec_tool("filesystem_read_file", path="/tmp/test.txt")

        mcp_client.call_tool.assert_called_once_with(
            "filesystem_read_file", {"path": "/tmp/test.txt"}
        )

    def test_uses_longest_matching_mcp_prefix(self, executor, mcp_registry):
        short_provider = MagicMock()
        short_provider.server_name = "web"

        long_provider = MagicMock()
        long_provider.server_name = "web_search"

        mcp_registry.providers = [short_provider, long_provider]

        with patch.object(agent_module.asyncio, "run") as run:
            executor.exec_tool("web_search_query", query="x")

        long_provider.call_tool.assert_called_once_with("web_search_query", {"query": "x"})
        short_provider.call_tool.assert_not_called()
        run.assert_called_once()

    def test_local_tool_is_not_called_when_mcp_matches(self, executor, tool_registry, mcp_registry):
        mcp_client = MagicMock()
        mcp_client.server_name = "filesystem"

        mcp_registry.providers = [mcp_client]

        with patch.object(agent_module.asyncio, "run"):
            executor.exec_tool("filesystem_read_file")

        tool_registry.get.assert_not_called()


# AgentExecutor.process()


class TestAgentExecutorProcess:
    def test_process_completes_with_answer(self, executor, provider, memory, final_chunks):
        ctx = [{"role": "user", "content": "Hello"}]

        decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
        )

        executor.decide = Mock(return_value=decision)

        provider.generate.return_value = iter(final_chunks)

        result = list(executor.process("test-model", ctx, memory_enabled=True))

        assert "".join(item.content for item in result) == "Final answer."

        assert executor.state.status == AgentStatus.COMPLETED
        assert executor.state.iteration == 0

        memory.decide_to_memorize.assert_not_called()

        executor.memorize_final_answer(
            "test-model",
            "Final answer.",
            memory_enabled=True,
        )

        memory.decide_to_memorize.assert_called_once()
        assert memory.decide_to_memorize.call_args.args[0][-1] == {
            "role": "assistant",
            "content": "Final answer.",
        }

    def test_process_skips_memory_when_disabled(self, executor, provider, memory):
        decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
        )

        executor.decide = Mock(return_value=decision)
        provider.generate.return_value = iter([])

        list(executor.process("test-model", [{"role": "user", "content": "Hello"}]))

        memory.decide_to_memorize.assert_not_called()

    def test_process_stops_when_canceled_before_start(self, executor, provider):
        import threading

        cancel_event = threading.Event()
        cancel_event.set()
        executor.decide = Mock()

        result = list(
            executor.process(
                "test-model",
                [{"role": "user", "content": "Hello"}],
                cancel_event=cancel_event,
            )
        )

        assert result == []
        assert executor.state.status == AgentStatus.CANCELED
        executor.decide.assert_not_called()
        provider.generate.assert_not_called()

    def test_process_stops_when_canceled_during_decision(self, executor, provider):
        import threading

        cancel_event = threading.Event()

        def decide_side_effect(*args, **kwargs):
            cancel_event.set()
            return SimpleNamespace(
                content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "x"}})}
            )

        executor.decide = Mock(side_effect=decide_side_effect)
        executor.exec_tool = Mock()

        result = list(
            executor.process(
                "test-model",
                [{"role": "user", "content": "Search"}],
                cancel_event=cancel_event,
            )
        )

        assert result == []
        assert executor.state.status == AgentStatus.CANCELED
        executor.exec_tool.assert_not_called()
        provider.generate.assert_not_called()

    def test_process_forwards_cancel_event_to_tools(self, executor, provider):
        import threading

        cancel_event = threading.Event()
        tool_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "x"}})}
        )
        answer_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
        )

        executor.decide = Mock(side_effect=[tool_decision, answer_decision])
        executor.exec_tool = Mock(return_value=json.dumps({"content": "ok"}))
        provider.generate.return_value = iter([])

        list(
            executor.process(
                "test-model",
                [{"role": "user", "content": "Search"}],
                cancel_event=cancel_event,
            )
        )

        executor.exec_tool.assert_called_once_with(
            tool_name="rag",
            cancel_event=cancel_event,
            query="x",
        )

    def test_process_executes_local_tool(self, executor, provider):
        ctx = [{"role": "user", "content": "Search something"}]

        tool_decision = SimpleNamespace(
            content={
                "content": json.dumps({"tool_name": "rag", "parameters": {"query": "Cognium"}})
            }
        )

        answer_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
        )

        executor.decide = Mock(side_effect=[tool_decision, answer_decision])

        executor.exec_tool = Mock(return_value=json.dumps({"content": "Search result"}))

        provider.generate.return_value = iter([])

        list(executor.process("test-model", ctx))

        executor.exec_tool.assert_called_once_with(tool_name="rag", query="Cognium")

        assert executor.state.status == AgentStatus.COMPLETED

    def test_process_executes_memory_retrieval(self, executor, memory, provider):
        retrieval_decision = SimpleNamespace(
            content={
                "content": json.dumps(
                    {"tool_name": "memory_retrieval", "parameters": {"query": "User preferences"}}
                )
            }
        )

        answer_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
        )

        executor.decide = Mock(side_effect=[retrieval_decision, answer_decision])

        memory.memory_retrieval.return_value = json.dumps({"content": "Retrieved memory"})

        provider.generate.return_value = iter([])

        list(
            executor.process(
                "test-model",
                [{"role": "user", "content": "Hello"}],
                memory_enabled=True,
            )
        )

        memory.memory_retrieval.assert_called_once_with(query="User preferences")

    def test_process_handles_image_attachments(self, executor, provider):
        image_decision = SimpleNamespace(
            content={
                "content": json.dumps(
                    {"tool_name": "generate_image", "parameters": {"prompt": "A robot"}}
                )
            }
        )

        answer_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
        )

        executor.decide = Mock(side_effect=[image_decision, answer_decision])

        executor.exec_tool = Mock(
            return_value=json.dumps(
                {
                    "metadata": {"attachments": [{"name": "robot.png"}]},
                    "content": {"image_name": "robot.png"},
                }
            )
        )

        provider.generate.return_value = iter(
            [SimpleNamespace(content="Image generated", metadata={})]
        )

        result = list(
            executor.process("test-model", [{"role": "user", "content": "Generate an image"}])
        )
        content_items = [item for item in result if item.content]

        assert executor.state.status == AgentStatus.COMPLETED
        assert len(content_items) == 1
        assert content_items[0].content == "Image generated"
        assert content_items[0].attachments == [{"name": "robot.png"}]

    def test_process_feeds_tool_exception_back_to_model(self, executor, provider):
        tool_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "x"}})}
        )
        answer_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
        )

        executor.decide = Mock(side_effect=[tool_decision, answer_decision])
        executor.exec_tool = Mock(side_effect=RuntimeError("boom"))
        provider.generate.return_value = iter([])

        with patch.object(agent_module, "ErrorHandler") as handler:
            list(executor.process("test-model", [{"role": "user", "content": "Search"}]))

        assert executor.state.status == AgentStatus.COMPLETED
        handler.return_value.register.assert_called_once()
        kwargs = handler.return_value.register.call_args.kwargs
        assert kwargs["code"] == "TOOL_EXECUTION_ERROR"
        assert any(
            "Tool 'rag' failed: boom" in message.get("content", "")
            for message in executor.state.messages
        )

    def test_process_collects_generic_tool_attachments(self, executor, provider):
        tool_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "custom_tool", "parameters": {}})}
        )
        answer_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
        )

        executor.decide = Mock(side_effect=[tool_decision, answer_decision])
        executor.exec_tool = Mock(
            return_value=json.dumps(
                {
                    "metadata": {"attachments": [{"name": "report.pdf"}, {"name": ""}]},
                    "content": "done",
                }
            )
        )
        provider.generate.return_value = iter([SimpleNamespace(content="Here", metadata={})])

        result = list(
            executor.process("test-model", [{"role": "user", "content": "Make a report"}])
        )
        content_items = [item for item in result if item.content]

        assert content_items[0].attachments == [{"name": "report.pdf"}]

    def test_process_handles_memory_module_exception(self, executor, memory, provider):
        memory.decide_to_memorize.side_effect = RuntimeError("Memory error")

        executor.decide = Mock(
            return_value=SimpleNamespace(
                content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
            )
        )

        provider.generate.return_value = iter([SimpleNamespace(content="Answer", metadata={})])

        list(
            executor.process(
                "test-model",
                [{"role": "user", "content": "Hello"}],
                memory_enabled=True,
            )
        )

        with patch.object(agent_module, "ErrorHandler") as handler:
            executor.memorize_final_answer(
                "test-model",
                "Answer",
                memory_enabled=True,
            )

            handler.return_value.register.assert_called_once()

    def test_process_handles_inference_exception(self, executor, provider):
        executor.decide = Mock(side_effect=RuntimeError("Inference error"))

        with patch.object(agent_module, "ErrorHandler") as handler:
            result = list(executor.process("test-model", [{"role": "user", "content": "Hello"}]))

        assert executor.state.status == AgentStatus.FAILED

        handler.return_value.register.assert_called_once()

        assert any("Inference error" in message["content"] for message in executor.state.messages)

        assert not result

    def test_process_respects_max_repetitions(self, executor, provider, monkeypatch):
        monkeypatch.setattr(agent_module, "MAX_REPETITIONS", 2)

        tool_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "test"}})}
        )

        executor.decide = Mock(return_value=tool_decision)
        executor.exec_tool = Mock(return_value=json.dumps({"content": "result"}))

        provider.generate.return_value = iter([])

        list(executor.process("test-model", [{"role": "user", "content": "Search"}]))

        assert executor.decide.call_count == 2
        assert executor.exec_tool.call_count == 2

        assert executor.state.status == AgentStatus.COMPLETED
        assert executor.state.iteration == 0

    def test_process_uses_configured_max_iterations_and_reports_budget(self, executor, provider):
        tool_decision = SimpleNamespace(
            content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "x"}})}
        )

        executor.decide = Mock(return_value=tool_decision)
        executor.exec_tool = Mock(return_value=json.dumps({"content": "result"}))
        provider.generate.return_value = iter([])

        list(
            executor.process(
                "test-model",
                [{"role": "user", "content": "Search"}],
                max_agent_iterations=1,
            )
        )

        assert executor.decide.call_count == 1
        assert executor.exec_tool.call_count == 1
        assert executor.state.status == AgentStatus.COMPLETED
        assert any(
            "Iteration budget exhausted" in message.get("content", "")
            for message in executor.state.messages
        )

    def test_process_forwards_generation_config(self, executor, provider):
        executor.decide = Mock(
            return_value=SimpleNamespace(
                content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
            )
        )

        provider.generate.return_value = iter([])

        list(
            executor.process("test-model", [{"role": "user", "content": "Hello"}], temperature=0.5)
        )

        provider.generate.assert_called_once()

        assert provider.generate.call_args.kwargs["temperature"] == 0.5

    def test_process_resets_iteration_after_completion(self, executor, provider):
        executor.state.iteration = 5

        executor.decide = Mock(
            return_value=SimpleNamespace(
                content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
            )
        )

        provider.generate.return_value = iter([])

        list(executor.process("test-model", [{"role": "user", "content": "Hello"}]))

        assert executor.state.iteration == 0

    def test_process_uses_empty_attachment_list_by_default(self, executor, provider, final_chunks):
        executor.decide = Mock(
            return_value=SimpleNamespace(
                content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
            )
        )

        provider.generate.return_value = iter(final_chunks)

        result = list(executor.process("test-model", [{"role": "user", "content": "Hello"}]))

        assert all(item.attachments == [] for item in result)


def test_decision_parameters_are_instance_state():
    first = DecissorResponse('{"tool_name":"answer"}')
    second = DecissorResponse('{"tool_name":"answer"}')

    first.parameters["injected"] = True

    assert second.parameters == {}
    assert first.parameters is not second.parameters


def test_decision_rejects_non_object_json():
    with pytest.raises(ValueError):
        DecissorResponse('["answer"]')


def test_decision_rejects_non_object_parameters():
    with pytest.raises(ValueError):
        DecissorResponse('{"tool_name":"rag","parameters":[]}')


def test_process_yields_content_with_final_stop_chunk(executor, provider):
    decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
    )

    executor.decide = Mock(return_value=decision)
    provider.generate.return_value = iter(
        [SimpleNamespace(content="Last answer", metadata={"finish_reason": "stop"})]
    )

    result = list(executor.process("test-model", [{"role": "user", "content": "Hello"}]))

    assert [item.content for item in result] == ["Last answer"]


def test_process_yields_tool_progress_event(executor, provider):
    tool_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "x"}})}
    )
    answer_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
    )

    executor.decide = Mock(side_effect=[tool_decision, answer_decision])
    executor.exec_tool = Mock(return_value=json.dumps({"content": "result"}))
    provider.generate.return_value = iter([SimpleNamespace(content="Final", metadata={})])

    result = list(executor.process("test-model", [{"role": "user", "content": "Search"}]))

    progress = [item.progress for item in result if item.progress]

    assert progress == [
        {
            "stage": "tool",
            "tool": "rag",
            "iteration": 1,
            "max_iterations": 8,
        }
    ]
    assert [item.content for item in result if item.content] == ["Final"]


def test_process_records_condensed_tool_trace(executor, provider):
    tool_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "x"}})}
    )
    answer_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
    )

    executor.decide = Mock(side_effect=[tool_decision, answer_decision])
    executor.exec_tool = Mock(return_value=json.dumps({"content": "y" * 1000}))
    provider.generate.return_value = iter([])

    list(executor.process("test-model", [{"role": "user", "content": "Search"}]))

    trace = executor.state.tool_trace

    assert trace.startswith('rag({"query": "x"}) -> yyy')
    assert len(trace) <= agent_module.MAX_TOOL_TRACE_CHARS
    assert trace.endswith("...")


def test_process_keeps_empty_tool_response(executor, provider):
    tool_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "x"}})}
    )
    answer_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
    )

    executor.decide = Mock(side_effect=[tool_decision, answer_decision])
    executor.exec_tool = Mock(return_value=json.dumps({"content": None}))
    provider.generate.return_value = iter([])

    list(executor.process("test-model", [{"role": "user", "content": "Search"}]))

    assert any(
        message.get("role") == "tool" and message.get("content") == ""
        for message in executor.state.messages
    )


def test_process_serializes_dict_tool_response_as_json(executor, provider):
    tool_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "x"}})}
    )
    answer_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
    )

    executor.decide = Mock(side_effect=[tool_decision, answer_decision])
    executor.exec_tool = Mock(return_value=json.dumps({"content": {"key": "value"}}))
    provider.generate.return_value = iter([])

    list(executor.process("test-model", [{"role": "user", "content": "Search"}]))

    tool_messages = [
        message for message in executor.state.messages if message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert json.loads(tool_messages[0]["content"]) == {"key": "value"}


def test_process_uses_structured_tool_call_messages(executor, provider):
    tool_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "x"}})}
    )
    answer_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
    )

    executor.decide = Mock(side_effect=[tool_decision, answer_decision])
    executor.exec_tool = Mock(return_value=json.dumps({"content": "result"}))
    provider.generate.return_value = iter([])

    list(executor.process("test-model", [{"role": "user", "content": "Search"}]))

    assistant_calls = [message for message in executor.state.messages if message.get("tool_calls")]
    tool_messages = [
        message for message in executor.state.messages if message.get("role") == "tool"
    ]

    assert len(assistant_calls) == 1
    assert len(tool_messages) == 1

    call = assistant_calls[0]["tool_calls"][0]
    assert call["function"]["name"] == "rag"
    assert json.loads(call["function"]["arguments"]) == {"query": "x"}
    assert tool_messages[0]["tool_call_id"] == call["id"]
    assert tool_messages[0]["name"] == "rag"


def test_process_truncates_long_tool_response(executor, provider):
    tool_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "rag", "parameters": {"query": "Cognium"}})}
    )
    answer_decision = SimpleNamespace(
        content={"content": json.dumps({"tool_name": "answer", "parameters": {}})}
    )

    executor.decide = Mock(side_effect=[tool_decision, answer_decision])
    executor.exec_tool = Mock(return_value=json.dumps({"content": "x" * 5000}))
    provider.generate.return_value = iter([])

    list(
        executor.process(
            "test-model",
            [{"role": "user", "content": "Search"}],
            max_tool_response_chars=100,
        )
    )

    tool_messages = [
        message for message in executor.state.messages if message.get("role") == "tool"
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0]["content"].endswith("... [truncated]")
    assert len(tool_messages[0]["content"]) < 300
