import datetime

from pydantic import BaseModel, Field


class WebSocketAttachment(BaseModel):
    name: str


class WSChatRequest(BaseModel):
    model: str | None = None
    chat_id: int | None = None
    content: str
    attachments: list[WebSocketAttachment] = Field(default_factory=list)


class ChatRequest(BaseModel):
    model: str
    chat: str
    prompt: str

class MsgModelRequest(BaseModel):
    id: int | None
    role: str
    content: str
    timestamp: datetime.datetime | None


class ConfigRequest(BaseModel):
    sys_prt: str
    llm_model: str
    embedding_model: str
    diffusion_model: str
    temp: float
    max_tokens: int
    top_k: int
    top_p: float
    min_p: float
    stt_model: str
    tts_model: str
    voice: str
    tts_speed: float

class MCPConfigRequest(BaseModel):
    server_def: dict[str, dict]

class FileRequest(BaseModel):
    id: int
    name: str
    size: int
    path: str | None

class TTSRequest(BaseModel):
    chat_id: int
    msg_id: int
