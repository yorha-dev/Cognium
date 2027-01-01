import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from backend.app.agent import memory_module
from backend.app.agent.memory_module import AgentMemory


@pytest.fixture
def provider():
    return MagicMock()


@pytest.fixture
def embedder():
    instance = MagicMock()
    instance.generate.return_value = [0.1, 0.2, 0.3]
    return instance


@pytest.fixture
def memory(provider, embedder):
    with (
        patch.object(memory_module, "AIRegistry") as registry,
        patch.object(
            memory_module, "check_cfg_file", return_value={"embedding_model": "test-embedding"}
        ),
    ):
        registry.return_value.get.side_effect = lambda name: (
            embedder if name == "embedding" else MagicMock()
        )
        return AgentMemory(provider)


def response(content):
    return SimpleNamespace(content={"content": json.dumps(content)})


def make_memory(mem_id: int, content: str, embedding: list[float]):
    memory = MagicMock(
        id=mem_id,
        created_at=None,
        modified_at=None,
        used_model="model",
        content=content,
        embedding=embedding,
    )

    return memory


class TestAgentMemoryInitialization:
    def test_uses_configured_embedding_model(self, provider, embedder):
        with (
            patch.object(memory_module, "AIRegistry") as registry,
            patch.object(
                memory_module,
                "check_cfg_file",
                return_value={"embedding_model": "configured-model"},
            ),
        ):
            registry.return_value.get.return_value = embedder

            memory = AgentMemory(provider)

        assert memory._provider is provider
        assert memory._embedder is embedder
        assert memory._emb_model_name == "configured-model"

    def test_falls_back_to_llamacpp_model_directory(self, provider, embedder):
        llamacpp = MagicMock()
        llamacpp.get_model_path.return_value = "/models/embedding-model/model.gguf"

        with (
            patch.object(memory_module, "AIRegistry") as registry,
            patch.object(memory_module, "check_cfg_file", return_value={}),
        ):
            registry.return_value.get.side_effect = lambda name: (
                embedder if name == "embedding" else llamacpp
            )

            memory = AgentMemory(provider)

        assert memory._emb_model_name == "embedding-model"


class TestDecideToMemorize:
    def test_does_not_create_memory_when_memo_is_null(self, memory, provider):
        provider.generate.return_value = response({"memo": None})

        with (
            patch.object(memory_module.db, "search_memory") as search,
            patch.object(memory_module.db, "create_memory") as create,
        ):
            memory.decide_to_memorize(
                [{"role": "user", "content": "Hello, my name is Alex."}], "test-model"
            )

        search.assert_not_called()
        create.assert_not_called()

    def test_creates_memory_when_no_similar_memory_exists(self, memory, provider, embedder):
        provider.generate.return_value = response({"memo": "The user prefers Python."})

        with (
            patch.object(memory_module.db, "search_memory", return_value=[]),
            patch.object(memory_module.db, "create_memory") as create,
        ):
            memory.decide_to_memorize(
                [{"role": "user", "content": "I prefer Python."}], "test-model", temperature=0.2
            )

        embedder.generate.assert_called_once_with("test-embedding", text="The user prefers Python.")
        create.assert_called_once_with(
            content="The user prefers Python.",
            embedding=[0.1, 0.2, 0.3],
            used_model="test-embedding",
            owner="default",
        )

    def test_passes_messages_without_original_system_message(self, memory, provider):
        provider.generate.return_value = response({"memo": None})

        messages = [
            {"role": "system", "content": "Original system prompt"},
            {"role": "user", "content": "I use Python."},
        ]

        memory.decide_to_memorize(messages, "test-model")

        sent_messages = provider.generate.call_args.kwargs["messages"]

        assert len(sent_messages) == 2
        assert sent_messages[0]["role"] == "system"
        assert "memory decision component" in sent_messages[0]["content"]
        assert sent_messages[1] == messages[1]

    def test_uses_existing_memories_to_decide_action(self, memory, provider):
        provider.generate.side_effect = [
            response({"memo": "The user prefers Python."}),
            response({"action": "ignore", "content": None}),
        ]

        existing = [make_memory(mem_id=1, content="The user uses Python.", embedding=[0.1])]

        with (
            patch.object(memory_module.db, "search_memory", return_value=existing),
            patch.object(memory_module.db, "create_memory") as create,
            patch.object(memory_module.db, "update_memory") as update,
        ):
            memory.decide_to_memorize(
                [{"role": "user", "content": "I prefer Python."}], "test-model"
            )

        assert provider.generate.call_count == 2
        create.assert_not_called()
        update.assert_not_called()

    def test_creates_memories_from_comparison_result(self, memory, provider):
        provider.generate.side_effect = [
            response({"memo": "The user uses Python."}),
            response(
                {
                    "action": "create",
                    "content": ["The user uses Python.", "The user works with FastAPI."],
                }
            ),
        ]

        with (
            patch.object(
                memory_module.db,
                "search_memory",
                return_value=[
                    make_memory(mem_id=1, content="The user is a developer.", embedding=[0.1])
                ],
            ),
            patch.object(memory_module.db, "create_memory") as create,
        ):
            memory.decide_to_memorize(
                [{"role": "user", "content": "I use Python and FastAPI."}], "test-model"
            )

        assert create.call_count == 2
        assert create.call_args_list[0].kwargs["content"] == ("The user uses Python.")
        assert create.call_args_list[1].kwargs["content"] == ("The user works with FastAPI.")

    def test_updates_existing_memories(self, memory, provider):
        provider.generate.side_effect = [
            response({"memo": "The user uses Python."}),
            response(
                {
                    "action": "update",
                    "content": [
                        {"mem_id": 7, "new_content": "The user develops primarily in Python."}
                    ],
                }
            ),
        ]

        with (
            patch.object(
                memory_module.db,
                "search_memory",
                return_value=[
                    make_memory(mem_id=7, content="The user knows Python.", embedding=[0.1])
                ],
            ),
            patch.object(memory_module.db, "update_memory") as update,
        ):
            memory.decide_to_memorize(
                [{"role": "user", "content": "I develop in Python."}], "test-model"
            )

        update.assert_called_once_with(
            mem_id=7,
            content="The user develops primarily in Python.",
            embedding=[0.1, 0.2, 0.3],
            used_model="test-embedding",
            owner="default",
        )

    def test_propagates_invalid_decision_json(self, memory, provider):
        provider.generate.return_value = response({"memo": "Some memory."})

        with patch.object(
            memory_module.db,
            "search_memory",
            return_value=[make_memory(mem_id=1, content="Existing memory.", embedding=[0.1])],
        ):
            provider.generate.side_effect = [
                response({"memo": "Some memory."}),
                SimpleNamespace(content={"content": "invalid-json"}),
            ]

            with pytest.raises(json.JSONDecodeError):
                memory.decide_to_memorize(
                    [{"role": "user", "content": "Remember this."}], "test-model"
                )

    def test_propagates_provider_exception(self, memory, provider):
        provider.generate.side_effect = RuntimeError("Provider failed")

        with pytest.raises(RuntimeError, match="Provider failed"):
            memory.decide_to_memorize(
                [{"role": "user", "content": "Hello, my name is Alex."}], "test-model"
            )


def test_clamps_long_memo_and_uses_configured_top_k(provider, embedder):
    with (
        patch.object(memory_module, "AIRegistry") as registry,
        patch.object(
            memory_module,
            "check_cfg_file",
            return_value={
                "embedding_model": "test-embedding",
                "memory_top_k": 2,
                "max_memory_chars": 50,
            },
        ),
    ):
        registry.return_value.get.side_effect = lambda name: (
            embedder if name == "embedding" else MagicMock()
        )
        memory = AgentMemory(provider)

    provider.generate.return_value = response({"memo": "x" * 200})

    with (
        patch.object(memory_module.db, "search_memory", return_value=[]) as search,
        patch.object(memory_module.db, "create_memory") as create,
    ):
        memory.decide_to_memorize([{"role": "user", "content": "I prefer Python."}], "test-model")

    assert search.call_args.kwargs["top_k"] == 2
    assert create.call_args.kwargs["content"] == "x" * 50


def test_skips_memorization_for_trivially_short_conversation(memory, provider):
    with (
        patch.object(memory_module.db, "search_memory") as search,
        patch.object(memory_module.db, "create_memory") as create,
    ):
        memory.decide_to_memorize([{"role": "user", "content": "hi"}], "test-model")

    provider.generate.assert_not_called()
    search.assert_not_called()
    create.assert_not_called()


class TestCompareMemories:
    def test_sends_new_and_existing_memories_to_provider(self, memory, provider):
        provider.generate.return_value = response({"action": "ignore", "content": None})

        result = memory.compare_memories(
            "New memory",
            [make_memory(mem_id=1, content="Existing memory", embedding=[0.1])],
            model_name="test-model",
            temperature=0.3,
        )

        assert json.loads(result)["action"] == "ignore"

        kwargs = provider.generate.call_args.kwargs
        assert kwargs["model_name"] == "test-model"
        assert kwargs["response_format"] == {"type": "json_object"}
        assert kwargs["stream"] is False
        assert "New memory" in kwargs["messages"][1]["content"]
        assert "Existing memory" in kwargs["messages"][1]["content"]

        prompt = kwargs["messages"][1]["content"]
        serialized = prompt.split("<current_memories>")[1].split("</current_memories>")[0]
        assert json.loads(serialized) == [{"memo_id": 1, "content": "Existing memory"}]


class TestMemoryRetrieval:
    def test_returns_serialized_memories(self, memory, embedder):
        memories = [
            make_memory(mem_id=1, content="Uses Python.", embedding=[0.1, 0.2]),
            make_memory(mem_id=2, content="Works with FastAPI.", embedding=[0.1, 0.2]),
        ]

        with patch.object(memory_module.db, "search_memory", return_value=memories) as search:
            result = json.loads(memory.memory_retrieval("What does the user use?"))

        embedder.generate.assert_called_once_with("test-embedding", text="What does the user use?")
        search.assert_called_once_with(
            [0.1, 0.2, 0.3],
            top_k=5,
            used_model="test-embedding",
            owner="default",
        )

        assert result["metadata"]["query"] == "What does the user use?"
        assert result["content"] == [
            {"mem_id": 1, "text": "Uses Python."},
            {"mem_id": 2, "text": "Works with FastAPI."},
        ]

    def test_returns_empty_content_when_no_memories_exist(self, memory):
        with patch.object(memory_module.db, "search_memory", return_value=[]):
            result = json.loads(memory.memory_retrieval("Unknown information"))

        assert result["content"] == []
