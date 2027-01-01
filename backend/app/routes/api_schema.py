import datetime
from typing import Literal

from pydantic import BaseModel, Field


class WebSocketAttachment(BaseModel):
    name: str = Field(min_length=1, max_length=255)


class WSChatRequest(BaseModel):
    model: str | None = Field(default=None, max_length=255)
    chat_id: int | None = Field(default=None, ge=0)
    content: str = Field(min_length=1, max_length=100_000)
    attachments: list[WebSocketAttachment] = Field(default_factory=list)


class ChatRequest(BaseModel):
    model: str = Field(max_length=255)
    chat: str
    prompt: str


class MsgModelRequest(BaseModel):
    id: int | None = Field(default=None, ge=1)
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(max_length=1_000_000)
    timestamp: datetime.datetime | None = None


class ConfigRequest(BaseModel):
    sys_prt: str = Field(max_length=50_000)
    llm_provider: str = Field(default="llamacpp", max_length=255)
    llm_model: str = Field(max_length=255)
    openai_base_url: str = Field(default="https://api.openai.com/v1", max_length=500)
    openai_timeout: float = Field(default=300.0, ge=1.0, le=3600.0)
    openai_vision_models: str = Field(default="", max_length=2000)
    embedding_model: str = Field(max_length=255)
    diffusion_model: str = Field(max_length=255)
    temp: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(ge=-1, le=131_072)
    top_k: int = Field(ge=1, le=200)
    top_p: float = Field(ge=0.0, le=1.0)
    min_p: float = Field(ge=0.0, le=1.0)
    stt_model: str = Field(max_length=255)
    tts_model: str = Field(max_length=255)
    voice: str = Field(max_length=100)
    tts_speed: float = Field(ge=0.5, le=2.0)
    memory_enabled: bool = False
    memory_owner: str = Field(default="default", max_length=100)
    memory_timeout: float = Field(default=60.0, ge=0.1, le=3600.0)
    memory_top_k: int = Field(default=5, ge=1, le=50)
    max_memory_chars: int = Field(default=1000, ge=50, le=100_000)
    memory_min_chars: int = Field(default=12, ge=0, le=100_000)
    max_context_messages: int = Field(default=20, ge=1, le=200)
    max_tool_response_chars: int = Field(default=4000, ge=100, le=100_000)
    max_agent_iterations: int = Field(default=8, ge=1, le=100)
    rag_embed_batch_size: int = Field(default=16, ge=1, le=256)
    max_summary_chunks: int = Field(default=50, ge=1, le=500)
    summary_max_tokens: int = Field(default=1024, ge=64, le=8192)
    max_summary_chars: int = Field(default=20000, ge=100, le=200_000)
    vision_history_images: bool = False
    exact_usage_metrics: bool = False


class MCPConfigRequest(BaseModel):
    server_def: dict[str, dict]


class FileRequest(BaseModel):
    id: int = Field(ge=1)
    name: str = Field(max_length=255)
    size: int = Field(ge=0)
    path: str | None = None


class TTSRequest(BaseModel):
    chat_id: int = Field(ge=1)
    msg_id: int = Field(ge=1)
