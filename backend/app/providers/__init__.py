from .ai_provider import AIProvider, AIRegistry, ModelResponse
from .image_gen import SDCppProvider
from .llamacpp.llamacpp_provider import LlamacppEmbedProvider, LlamacppProvider
from .mcp_provider import MCPClientProvider, MCPClientRegistry
from .openai_compat import OpenAICompatibleProvider, register_openai_compatible_providers
from .stt import STTProvider, STTRegistry, WhispercppProvider
from .tool_provider import (
    ImageGenTool,
    RagTool,
    SummarizeTool,
    Tool,
    ToolRegistry,
    WebFetchTool,
    WebSearchTool,
)
from .tts import (
    KittenttsProvider,
    TTSProvider,
    TTSRegistry,
    markdown_to_tts,
)
from .web_fetch_provider import (
    TrafilaturaWebFetch,
    WebFetchProvider,
    WebFetchRegistry,
    WebFetchResponse,
)
from .web_search_provider import DDGSWebSearch, WebSearchProvider, WebSearchRegistry


async def bootstrap():
    # AI Registry
    ai_registry = AIRegistry()

    ai_registry.register(LlamacppProvider())
    ai_registry.register(LlamacppEmbedProvider())
    ai_registry.register(SDCppProvider())
    register_openai_compatible_providers(ai_registry)

    # TTS Registry
    tts_registry = TTSRegistry()

    tts_registry.register(KittenttsProvider())

    # STT Registry
    stt_registry = STTRegistry()

    stt_registry.register(WhispercppProvider())

    # Web Search Engine Register
    search_registry = WebSearchRegistry()

    search_registry.register(DDGSWebSearch())

    # Web Fetch Engine Register
    fetch_registry = WebFetchRegistry()

    fetch_registry.register(TrafilaturaWebFetch())

    # Tool Resgistry
    tool_registry = ToolRegistry()

    tool_registry.register(RagTool())
    tool_registry.register(SummarizeTool())
    tool_registry.register(WebSearchTool())
    tool_registry.register(WebFetchTool())
    tool_registry.register(ImageGenTool())

    # MCP Client Register
    await MCPClientRegistry().warmup()
