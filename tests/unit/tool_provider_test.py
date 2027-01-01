import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import backend.app.providers.tool_provider as tool_provider
from backend.app.database.db_operations.db_summary_operations import Document, Summary


@pytest.fixture(autouse=True)
def reset_tool_registry():
    tool_provider.ToolRegistry._instance = None
    tool_provider.ToolRegistry._tools = {}

    tool_provider.RagTool._instance = None
    tool_provider.SummarizeTool._instance = None
    tool_provider.WebSearchTool._instance = None
    tool_provider.WebFetchTool._instance = None
    tool_provider.ImageGenTool._instance = None

    yield

    tool_provider.ToolRegistry._instance = None
    tool_provider.ToolRegistry._tools = {}

    tool_provider.RagTool._instance = None
    tool_provider.SummarizeTool._instance = None
    tool_provider.WebSearchTool._instance = None
    tool_provider.WebFetchTool._instance = None
    tool_provider.ImageGenTool._instance = None


@pytest.fixture
def document():
    return Document(id=1, name="file.txt", uri="/tmp/file.txt", size=100)


class DummyTool(tool_provider.Tool):
    @property
    def get_name(self):
        return "dummy"

    @property
    def get_use_schema(self):
        return {"type": "function", "function": {"name": "dummy"}}

    @property
    def description(self):
        return "Dummy tool"

    def exec(self, **kwargs):
        return kwargs


class TestToolRegistry:
    def test_registers_and_retrieves_tool(self):
        registry = tool_provider.ToolRegistry()
        tool = DummyTool()

        registry.register(tool)

        assert registry.get("dummy") is tool

    def test_returns_error_for_unknown_tool(self):
        registry = tool_provider.ToolRegistry()

        assert registry.get("missing") == ('Error: "missing" is not a valid tool.')

    def test_exposes_registered_tools(self):
        registry = tool_provider.ToolRegistry()
        tool = DummyTool()

        registry.register(tool)

        assert registry.tools == [("dummy", tool)]

    def test_registry_is_singleton(self):
        assert tool_provider.ToolRegistry() is tool_provider.ToolRegistry()


def test_deadline_caps_remaining_timeout_and_expires(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(tool_provider.time, "monotonic", lambda: now[0])

    deadline = tool_provider._Deadline(10.0)

    assert deadline.remaining(5.0) == 5.0

    now[0] = 106.0
    assert deadline.remaining(5.0) == pytest.approx(4.0)

    now[0] = 111.0

    with pytest.raises(TimeoutError):
        deadline.remaining(5.0)


class TestRagTool:
    def test_tools_are_singletons(self):
        assert tool_provider.RagTool() is tool_provider.RagTool()
        assert tool_provider.SummarizeTool() is tool_provider.SummarizeTool()
        assert tool_provider.WebSearchTool() is tool_provider.WebSearchTool()
        assert tool_provider.WebFetchTool() is tool_provider.WebFetchTool()
        assert tool_provider.ImageGenTool() is tool_provider.ImageGenTool()

    def test_exposes_function_schema(self):
        schema = tool_provider.RagTool().get_use_schema

        assert schema["function"]["name"] == "rag"
        assert schema["function"]["parameters"]["required"] == ["file_name", "query"]

    def test_returns_file_not_found(self, document):
        with (
            patch.object(tool_provider.db, "get_document_by_name", return_value=None),
            patch.object(
                tool_provider, "check_cfg_file", return_value={"embedding_model": "embedding-model"}
            ),
            patch.object(tool_provider, "AIRegistry") as registry,
        ):
            registry.return_value.get.return_value = MagicMock()

            result = json.loads(tool_provider.RagTool().exec(file_name="missing.txt", query="test"))

        assert result["content"] == "File not found."

    def test_uses_existing_chunks_without_reprocessing_document(self, document):
        chunks = [{"page": 0, "index": 2, "model": "embedding-model", "text": "Relevant content"}]

        embedder = MagicMock()
        embedder.generate.return_value = [0.1, 0.2]

        with (
            patch.object(
                tool_provider, "check_cfg_file", return_value={"embedding_model": "embedding-model"}
            ),
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(
                tool_provider.db,
                "get_chunk_models",
                return_value={"embedding-model"},
            ),
            patch.object(
                tool_provider.db, "chunk_similarity_search", return_value=chunks
            ) as search,
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "chunker") as chunker,
        ):
            registry.return_value.get.return_value = embedder

            result = json.loads(
                tool_provider.RagTool().exec(file_name="file.txt", query="question", top_k=3)
            )

        embedder.generate.assert_called_once_with("embedding-model", text="question")

        search.assert_called_once_with(document.id, [0.1, 0.2], 3)

        extractor.get.assert_not_called()
        chunker.assert_not_called()

        assert result["metadata"]["document"] == "file.txt"
        assert result["metadata"]["chunks"] == 1
        assert result["content"][0]["page"] == 0
        assert result["content"][0]["text"] == "Relevant content"

    def test_generates_embeddings_and_saves_chunks_when_missing(self, document):
        chunk = SimpleNamespace(page=0, section=0, index=0, text="Document content")

        embedder = MagicMock()
        embedder.generate.side_effect = [[0.1, 0.2], [0.3, 0.4]]

        with (
            patch.object(
                tool_provider, "check_cfg_file", return_value={"embedding_model": "embedding-model"}
            ),
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(tool_provider.db, "get_chunk_models", return_value=set()),
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "chunker", return_value=[chunk]),
            patch.object(tool_provider.db, "save_chunks") as save_chunks,
            patch.object(tool_provider.db, "chunk_similarity_search", return_value=[]) as search,
        ):
            registry.return_value.get.return_value = embedder
            extractor.get.return_value.get_section.return_value = "Section"

            result = json.loads(
                tool_provider.RagTool().exec(file_name="file.txt", query="question")
            )

        assert embedder.generate.call_args_list[0].args == ("embedding-model",)
        assert embedder.generate.call_args_list[0].kwargs == {"text": "Document content"}

        assert embedder.generate.call_args_list[1].args == ("embedding-model",)
        assert embedder.generate.call_args_list[1].kwargs == {"text": "question"}

        save_chunks.assert_called_once_with(
            document.id,
            [
                {
                    "page": 0,
                    "section": 0,
                    "model": "embedding-model",
                    "index": 0,
                    "text": "Document content",
                    "embedding": [0.1, 0.2],
                }
            ],
        )

        search.assert_called_once_with(document.id, [0.3, 0.4], 5)

        assert result["content"] == []
        assert result["metadata"]["chunks"] == 0

    def test_embeds_chunks_in_streamed_batches(self, document):
        chunks = [
            SimpleNamespace(page=0, section=0, index=index, text=f"chunk {index}")
            for index in range(3)
        ]
        embedder = MagicMock(spec=tool_provider.LlamacppEmbedProvider)
        embedder.generate_batch.side_effect = [
            [[0.1, 0.2], [0.3, 0.4]],
            [[0.5, 0.6]],
        ]
        embedder.generate.return_value = [0.9, 1.0]

        with (
            patch.object(
                tool_provider,
                "check_cfg_file",
                return_value={
                    "embedding_model": "embedding-model",
                    "rag_embed_batch_size": 2,
                },
            ),
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(tool_provider.db, "get_chunk_models", return_value=set()),
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "chunker", return_value=chunks),
            patch.object(tool_provider.db, "save_chunks") as save_chunks,
            patch.object(tool_provider.db, "chunk_similarity_search", return_value=[]),
        ):
            registry.return_value.get.return_value = embedder
            extractor.get.return_value.get_section.return_value = "Section"

            result = json.loads(
                tool_provider.RagTool().exec(file_name="file.txt", query="question")
            )

        batch_calls = embedder.generate_batch.call_args_list

        assert len(batch_calls) == 2
        assert batch_calls[0].args[1] == ["chunk 0", "chunk 1"]
        assert batch_calls[1].args[1] == ["chunk 2"]
        assert [chunk["embedding"] for chunk in save_chunks.call_args.args[1]] == [
            [0.1, 0.2],
            [0.3, 0.4],
            [0.5, 0.6],
        ]
        assert result["content"] == []

    def test_uses_default_top_k(self, document):
        embedder = MagicMock()
        embedder.generate.return_value = [0.1, 0.2]

        with (
            patch.object(
                tool_provider, "check_cfg_file", return_value={"embedding_model": "embedding-model"}
            ),
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(
                tool_provider.db,
                "get_chunk_models",
                return_value={"embedding-model"},
            ),
            patch.object(tool_provider.db, "chunk_similarity_search", return_value=[]) as search,
        ):
            registry.return_value.get.return_value = embedder

            tool_provider.RagTool().exec(file_name="file.txt", query="question")

        assert search.call_args.args[2] == 5

    def test_uses_model_path_when_embedding_model_is_not_configured(self, document):
        embedder = MagicMock()
        embedder.generate.return_value = [0.1, 0.2]

        llamacpp = MagicMock()
        llamacpp.get_model_path.return_value = "/models/embedding-model/model.gguf"

        with (
            patch.object(tool_provider, "check_cfg_file", return_value={}),
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(tool_provider, "LlamacppProvider") as provider,
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(
                tool_provider.db,
                "get_chunk_models",
                return_value={"embedding-model"},
            ),
            patch.object(tool_provider.db, "chunk_similarity_search", return_value=[]),
        ):
            registry.return_value.get.return_value = embedder
            provider.return_value = llamacpp

            tool_provider.RagTool().exec(file_name="file.txt", query="question")

        llamacpp.get_model_path.assert_called_once()


class TestSummarizeTool:
    def test_returns_file_not_found(self):
        with patch.object(tool_provider.db, "get_document_by_name", return_value=None):
            result = json.loads(tool_provider.SummarizeTool().exec(file_name="missing.txt"))

        assert result["content"] == "File not found."

    def test_returns_cached_summary(self, document):
        summary = Summary(id=1, document_id=document.id, text="Cached")

        with (
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(tool_provider.db, "get_summary", return_value=summary) as get_summary,
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "AIRegistry") as registry,
        ):
            result = json.loads(tool_provider.SummarizeTool().exec(file_name="file.txt"))

            get_summary.assert_called_once_with({"document_id": document.id})

            extractor.get.assert_not_called()
            registry.assert_not_called()

        assert result["content"] == "Cached"
        assert result["metadata"]["file_name"] == document.name

    def test_generates_and_persists_summary(self, document):
        model = MagicMock()
        model.get_model_path.return_value = "/models/llama/model.gguf"

        model.generate.side_effect = [
            iter([SimpleNamespace(content="Generated summary")]),
            iter([SimpleNamespace(content="Refined summary")]),
        ]

        chunk = SimpleNamespace(text="Document content")

        with (
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(tool_provider.db, "get_summary", return_value=None),
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(tool_provider, "chunker", return_value=[chunk]),
            patch.object(tool_provider.db, "save_summary") as save_summary,
        ):
            extractor.get.return_value.get_section.return_value = "Section"
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.SummarizeTool().exec(file_name="file.txt"))

        assert result["content"] == "Refined summary\n"

        assert model.generate.call_count == 2

        model.generate.assert_any_call(
            "llama",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a document summarization system. "
                        "Summarize the supplied document directly. "
                        "Do not output a template, schema, or instructions."
                    ),
                },
                {"role": "user", "content": "Document content"},
            ],
            max_tokens=1024,
        )

        model.generate.assert_any_call(
            "llama",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a document summarization system. "
                        "Summarize the supplied document directly. "
                        "Do not output a template, schema, or instructions."
                    ),
                },
                {"role": "user", "content": "Generated summary\n"},
            ],
            max_tokens=1024,
        )

        save_summary.assert_called_once_with(document.id, "Refined summary\n")

    def test_generates_summary_from_multiple_chunks(self, document):
        model = MagicMock()
        model.get_model_path.return_value = "/models/llama/model.gguf"

        model.generate.side_effect = [
            iter([SimpleNamespace(content="Part 1")]),
            iter([SimpleNamespace(content="Part 2")]),
            iter([SimpleNamespace(content="Final")]),
        ]

        chunks = [SimpleNamespace(text="First chunk"), SimpleNamespace(text="Second chunk")]

        with (
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(tool_provider.db, "get_summary", return_value=None),
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(tool_provider, "chunker", return_value=chunks),
            patch.object(tool_provider.db, "save_summary") as save_summary,
        ):
            extractor.get.return_value.get_section.return_value = "Section"
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.SummarizeTool().exec(file_name="file.txt"))

        assert result["content"] == "Final\n"
        assert model.generate.call_count == 3

        refinement_call = model.generate.call_args_list[-1]

        assert refinement_call.kwargs["messages"][1]["content"] == ("Part 1\nPart 2\n")

        save_summary.assert_called_once_with(document.id, "Final\n")

    def test_limits_summary_chunks(self, document):
        model = MagicMock()
        model.get_model_path.return_value = "/models/llama/model.gguf"
        model.generate.side_effect = [
            iter([SimpleNamespace(content="Part 1")]),
            iter([SimpleNamespace(content="Final")]),
        ]

        chunks = [
            SimpleNamespace(text="First chunk"),
            SimpleNamespace(text="Second chunk"),
            SimpleNamespace(text="Third chunk"),
        ]

        with (
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(tool_provider.db, "get_summary", return_value=None),
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(tool_provider, "chunker", return_value=chunks),
            patch.object(
                tool_provider,
                "check_cfg_file",
                return_value={"max_summary_chunks": 1},
            ),
            patch.object(tool_provider.db, "save_summary") as save_summary,
        ):
            extractor.get.return_value.get_section.return_value = "Section"
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.SummarizeTool().exec(file_name="file.txt"))

        assert result["content"] == "Final\n"
        assert model.generate.call_count == 2
        save_summary.assert_called_once()

    def test_summary_timeout_returns_structured_error(self, document, monkeypatch):
        import time

        model = MagicMock()
        model.get_model_path.return_value = "/models/llama/model.gguf"

        def slow_generate(*args, **kwargs):
            time.sleep(0.2)
            return iter([SimpleNamespace(content="Too late")])

        model.generate.side_effect = slow_generate
        monkeypatch.setattr(tool_provider, "SUMMARIZE_TIMEOUT", 0.01)

        with (
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(tool_provider.db, "get_summary", return_value=None),
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(
                tool_provider,
                "chunker",
                return_value=[SimpleNamespace(text="Chunk")],
            ),
            patch.object(tool_provider.db, "save_summary") as save_summary,
            patch.object(tool_provider, "ErrorHandler") as handler,
        ):
            extractor.get.return_value.get_section.return_value = "Section"
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.SummarizeTool().exec(file_name="file.txt"))

        assert result["content"] == "Document summarization timed out."
        save_summary.assert_not_called()
        handler.return_value.register.assert_called_once()

        kwargs = handler.return_value.register.call_args.kwargs

        assert kwargs["code"] == "SUMMARIZE_TIMEOUT"

    def test_summary_uses_provided_cancel_event(self, document):
        import threading

        model = MagicMock()
        model.get_model_path.return_value = "/models/llama/model.gguf"

        cancel_event = threading.Event()
        cancel_event.set()
        model.generate.side_effect = [
            iter([SimpleNamespace(content="Part 1")]),
            iter([SimpleNamespace(content="Final")]),
        ]

        with (
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(tool_provider.db, "get_summary", return_value=None),
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(
                tool_provider,
                "chunker",
                return_value=[SimpleNamespace(text="Chunk")],
            ),
            patch.object(tool_provider.db, "save_summary"),
        ):
            extractor.get.return_value.get_section.return_value = "Section"
            registry.return_value.get.return_value = model

            result = json.loads(
                tool_provider.SummarizeTool().exec(
                    file_name="file.txt",
                    cancel_event=cancel_event,
                )
            )

        assert result["content"] == "Document summarization canceled."
        model.generate.assert_not_called()

    def test_summary_first_chunk_over_limit_still_refines(self, document):
        model = MagicMock()
        model.get_model_path.return_value = "/models/llama/model.gguf"
        model.generate.side_effect = [
            iter([SimpleNamespace(content="x" * 200)]),
            iter([SimpleNamespace(content="Final")]),
        ]

        with (
            patch.object(tool_provider.db, "get_document_by_name", return_value=document),
            patch.object(tool_provider.db, "get_summary", return_value=None),
            patch.object(tool_provider, "Extractor") as extractor,
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(
                tool_provider,
                "chunker",
                return_value=[SimpleNamespace(text="Chunk")],
            ),
            patch.object(
                tool_provider,
                "check_cfg_file",
                return_value={"max_summary_chars": 100},
            ),
            patch.object(tool_provider.db, "save_summary") as save_summary,
        ):
            extractor.get.return_value.get_section.return_value = "Section"
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.SummarizeTool().exec(file_name="file.txt"))

        assert result["content"] == "Final\n"
        assert model.generate.call_count == 2

        refinement_call = model.generate.call_args_list[-1]

        assert refinement_call.kwargs["messages"][1]["content"] == "x" * 100
        save_summary.assert_called_once()


class TestWebSearchTool:
    def test_returns_message_when_query_is_missing(self):
        with patch.object(tool_provider, "WebSearchRegistry") as registry:
            registry.return_value.get.return_value = MagicMock()

            result = json.loads(tool_provider.WebSearchTool().exec())

        assert result["content"] == "No query to search"

    def test_delegates_search_to_provider(self):
        engine = MagicMock(spec=tool_provider.WebSearchProvider)
        engine.search.return_value = [{"title": "Result"}]

        with patch.object(tool_provider, "WebSearchRegistry") as registry:
            registry.return_value.get.return_value = engine

            result = json.loads(tool_provider.WebSearchTool().exec(query="Cognium", max_results=3))

        engine.search.assert_called_once_with(query="Cognium", max_results=3)

        assert result["content"] == [{"title": "Result"}]

    def test_uses_default_max_results(self):
        engine = MagicMock(spec=tool_provider.WebSearchProvider)
        engine.search.return_value = []

        with patch.object(tool_provider, "WebSearchRegistry") as registry:
            registry.return_value.get.return_value = engine

            tool_provider.WebSearchTool().exec(query="Cognium")

        engine.search.assert_called_once_with(query="Cognium", max_results=10)


class TestWebFetchTool:
    def test_returns_message_when_url_is_missing(self):
        with patch.object(tool_provider, "WebFetchRegistry") as registry:
            registry.return_value.get.return_value = MagicMock()

            result = json.loads(tool_provider.WebFetchTool().exec())

        assert result["content"] == "No URL to search"

    def test_delegates_fetch_to_provider(self):
        engine = MagicMock(spec=tool_provider.WebFetchProvider)
        engine.fetch.return_value = SimpleNamespace(
            url="https://example.com",
            title="Example",
            author="Author",
            date="2026-01-01",
            content="Page content",
        )

        with patch.object(tool_provider, "WebFetchRegistry") as registry:
            registry.return_value.get.return_value = engine

            result = json.loads(tool_provider.WebFetchTool().exec(url="https://example.com"))

        engine.fetch.assert_called_once_with(url="https://example.com")

        assert result["content"]["url"] == "https://example.com"
        assert result["content"]["title"] == "Example"
        assert result["content"]["author"] == "Author"
        assert result["content"]["date"] == "2026-01-01"
        assert result["content"]["page_text"] == "Page content"


class TestImageGenTool:
    def test_returns_error_when_generation_fails(self):
        model = MagicMock()
        model.generate.side_effect = RuntimeError("Generation failed")

        with (
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(
                tool_provider, "check_cfg_file", return_value={"diffusion_model": "model"}
            ),
            patch.object(tool_provider, "ErrorHandler") as handler,
        ):
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.ImageGenTool().exec(prompt="A robot"))

        assert result["content"] == "Error: while generating image."

        handler.return_value.register.assert_called_once()

        kwargs = handler.return_value.register.call_args.kwargs

        assert kwargs["code"] == "IMAGE_GENERATION_ERROR"
        assert kwargs["source"] == "image_gen_tool"

    def test_saves_generated_image_and_registers_document(self, tmp_path):
        image = MagicMock()
        model = MagicMock()
        model.generate.return_value = [image]

        with (
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(
                tool_provider, "check_cfg_file", return_value={"diffusion_model": "model"}
            ),
            patch.object(tool_provider, "PATH", (str(tmp_path), None)),
            patch.object(tool_provider.db, "create_document") as create_document,
            patch.object(tool_provider.os.path, "getsize", return_value=1024),
        ):
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.ImageGenTool().exec(prompt="A robot"))

        image_name = result["content"]["image_name"]

        assert image_name.endswith(".png")

        image.save.assert_called_once_with(str(tmp_path / "Generated" / image_name), format="PNG")

        create_document.assert_called_once_with(
            name=image_name, size=1024, uri=str(tmp_path / "Generated" / image_name)
        )

        assert result["metadata"]["prompt"] == "A robot"
        assert result["metadata"]["attachments"] == [{"name": image_name}]

    def test_returns_error_when_image_cannot_be_saved(self):
        image = MagicMock()
        image.save.side_effect = OSError("Disk full")

        model = MagicMock()
        model.generate.return_value = [image]

        with (
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(
                tool_provider, "check_cfg_file", return_value={"diffusion_model": "model"}
            ),
            patch.object(tool_provider, "PATH", ("/tmp", None)),
            patch.object(tool_provider, "ErrorHandler") as handler,
        ):
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.ImageGenTool().exec(prompt="A robot"))

        assert result["content"] == "Failed to save image"

        kwargs = handler.return_value.register.call_args.kwargs

        assert kwargs["code"] == "SAVE_IMAGE_ERROR"
        assert kwargs["source"] == "image_gen_tool"

    def test_uses_second_path_when_first_path_is_unavailable(self, tmp_path):
        image = MagicMock()
        model = MagicMock()
        model.generate.return_value = [image]

        with (
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(
                tool_provider, "check_cfg_file", return_value={"diffusion_model": "model"}
            ),
            patch.object(tool_provider, "PATH", (None, str(tmp_path))),
            patch.object(tool_provider.db, "create_document") as create_document,
            patch.object(tool_provider.os.path, "getsize", return_value=512),
        ):
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.ImageGenTool().exec(prompt="A robot"))

        image_name = result["content"]["image_name"]

        expected_path = str(tmp_path / "Generated" / image_name)

        image.save.assert_called_once_with(expected_path, format="PNG")

        assert create_document.call_args.kwargs["uri"] == expected_path


class TestToolTimeouts:
    def test_web_search_timeout_returns_structured_error(self, monkeypatch):
        import time

        engine = MagicMock(spec=tool_provider.WebSearchProvider)

        def slow_search(*args, **kwargs):
            time.sleep(0.2)
            return []

        engine.search.side_effect = slow_search

        monkeypatch.setattr(tool_provider, "WEB_SEARCH_TIMEOUT", 0.01)

        with (
            patch.object(tool_provider, "WebSearchRegistry") as registry,
            patch.object(tool_provider, "ErrorHandler") as handler,
        ):
            registry.return_value.get.return_value = engine

            result = json.loads(tool_provider.WebSearchTool().exec(query="Cognium"))

        assert result["content"] == "Web search timed out."
        handler.return_value.register.assert_called_once()

        kwargs = handler.return_value.register.call_args.kwargs

        assert kwargs["code"] == "WEB_SEARCH_TIMEOUT"

    def test_image_generation_timeout_returns_structured_error(self, monkeypatch):
        import time

        model = MagicMock()

        def slow_generate(*args, **kwargs):
            time.sleep(0.2)
            return []

        model.generate.side_effect = slow_generate

        monkeypatch.setattr(tool_provider, "IMAGE_GENERATION_TIMEOUT", 0.01)

        with (
            patch.object(tool_provider, "AIRegistry") as registry,
            patch.object(
                tool_provider,
                "check_cfg_file",
                return_value={"diffusion_model": "model"},
            ),
            patch.object(tool_provider, "ErrorHandler") as handler,
        ):
            registry.return_value.get.return_value = model

            result = json.loads(tool_provider.ImageGenTool().exec(prompt="A robot"))

        assert result["content"] == "Image generation timed out."
        handler.return_value.register.assert_called_once()

        kwargs = handler.return_value.register.call_args.kwargs

        assert kwargs["code"] == "IMAGE_GENERATION_TIMEOUT"


def test_web_fetch_timeout_returns_structured_error(monkeypatch):
    import time

    engine = MagicMock(spec=tool_provider.WebFetchProvider)

    def slow_fetch(*args, **kwargs):
        time.sleep(0.2)
        return "late"

    engine.fetch.side_effect = slow_fetch
    monkeypatch.setattr(tool_provider, "WEB_FETCH_TIMEOUT", 0.01)

    with (
        patch.object(tool_provider, "WebFetchRegistry") as registry,
        patch.object(tool_provider, "ErrorHandler") as handler,
    ):
        registry.return_value.get.return_value = engine

        result = json.loads(tool_provider.WebFetchTool().exec(url="https://example.com"))

    assert result["content"] == "Web fetch timed out."
    handler.return_value.register.assert_called_once()
    assert handler.return_value.register.call_args.kwargs["code"] == "WEB_FETCH_TIMEOUT"


def test_tools_return_canceled_when_cancel_event_is_set():
    import threading

    cancel_event = threading.Event()
    cancel_event.set()

    rag = json.loads(
        tool_provider.RagTool().exec(file_name="file.txt", query="test", cancel_event=cancel_event)
    )
    search = json.loads(
        tool_provider.WebSearchTool().exec(query="Cognium", cancel_event=cancel_event)
    )
    fetch = json.loads(
        tool_provider.WebFetchTool().exec(url="https://example.com", cancel_event=cancel_event)
    )

    assert rag["content"] == "RAG search canceled."
    assert search["content"] == "Web search canceled."
    assert fetch["content"] == "Web fetch canceled."


def test_web_fetch_tool_handles_provider_cancellation():
    engine = MagicMock(spec=tool_provider.WebFetchProvider)
    engine.fetch.side_effect = tool_provider.FetchCanceledError("canceled")

    with patch.object(tool_provider, "WebFetchRegistry") as registry:
        registry.return_value.get.return_value = engine

        result = json.loads(tool_provider.WebFetchTool().exec(url="https://example.com"))

    assert result["content"] == "Web fetch canceled."


def test_rag_timeout_returns_structured_error(document, monkeypatch):
    import time

    embedder = MagicMock()

    def slow_generate(*args, **kwargs):
        time.sleep(0.2)
        return [0.1, 0.2]

    embedder.generate.side_effect = slow_generate
    monkeypatch.setattr(tool_provider, "RAG_TIMEOUT", 0.01)

    with (
        patch.object(
            tool_provider,
            "check_cfg_file",
            return_value={"embedding_model": "embedding-model"},
        ),
        patch.object(tool_provider, "AIRegistry") as registry,
        patch.object(tool_provider.db, "get_document_by_name", return_value=document),
        patch.object(
            tool_provider.db,
            "get_chunk_models",
            return_value={"embedding-model"},
        ),
        patch.object(tool_provider.db, "chunk_similarity_search") as search,
        patch.object(tool_provider, "ErrorHandler") as handler,
    ):
        registry.return_value.get.return_value = embedder

        result = json.loads(tool_provider.RagTool().exec(file_name="file.txt", query="question"))

    assert result["content"] == "RAG search timed out."
    search.assert_not_called()
    handler.return_value.register.assert_called_once()
    assert handler.return_value.register.call_args.kwargs["code"] == "RAG_TIMEOUT"
