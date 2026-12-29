import asyncio
import json
import os
import shutil
import tempfile
import time
import traceback
from platform import system
from threading import Thread

import database as db
from agent import AgentExcutor
from config import (
    MODELS_PATH,
    PATH,
    PLATFORM_SLASH,
    check_cfg_file,
    get_config_dir,
    write_cfg_file,
)
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from fastapi import (
    APIRouter,
    Body,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse, Response
from providers import LlamacppProvider, MCPClientRegistry, STTRegistry, TTSRegistry, markdown_to_tts
from security import validate_websocket_origin
from websocket_manager import websocket_manager

from .api_schema import ConfigRequest, MCPConfigRequest, MsgModelRequest, TTSRequest

router = APIRouter()


def _mcp_config_path() -> str:
    return os.path.join(get_config_dir(), 'mcp_config.json')


def _load_mcp_config() -> dict:
    config_path = _mcp_config_path()

    if not os.path.isfile(config_path):
        return {'mcpServers': []}

    try:
        with open(config_path, encoding='UTF-8') as mcp_file:
            content = mcp_file.read().strip()

        if not content:
            return {'mcpServers': []}

        config = json.loads(content)
    except (OSError, ValueError, json.JSONDecodeError):
        return {'mcpServers': []}

    if not isinstance(config, dict):
        return {'mcpServers': []}

    if not isinstance(config.get('mcpServers'), list):
        config['mcpServers'] = []

    return config


def _save_mcp_config(config: dict) -> None:
    config_dir = get_config_dir()
    os.makedirs(config_dir, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(
        dir=config_dir,
        prefix='.mcp_config.',
        suffix='.tmp'
    )

    try:
        with os.fdopen(fd, 'w', encoding='UTF-8') as mcp_file:
            json.dump(config, mcp_file)

        os.replace(temp_path, _mcp_config_path())
    except Exception:
        try:
            os.unlink(temp_path)
        except OSError:
            pass

        raise


def _validate_server_definition(server_def: dict) -> str:
    if not isinstance(server_def, dict) or len(server_def) != 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="server_def must contain exactly one server"
        )

    server_name, settings = next(iter(server_def.items()))

    if not isinstance(server_name, str) or not server_name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Server name must be a non-empty string"
        )

    if not isinstance(settings, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Server settings must be an object"
        )

    command = settings.get('command')
    script = settings.get('script')

    if not isinstance(command, str) or not command.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Server command must be a non-empty string"
        )

    if not isinstance(script, str) or not script.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Server script must be a non-empty string"
        )

    return server_name


@router.get("/health")
async def health():
    return {"detail": "System is healthy"}

@router.websocket('/ws')
async def websocket(ws: WebSocket):
    if not validate_websocket_origin(ws):
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket_manager.connect(ws)

    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def producer(context):
        try:
            cfg = check_cfg_file()

            stream = AgentExcutor().process(
                cfg.get('llm_model', ''),
                context,
                **cfg
            )

            for chunk in stream:
                asyncio.run_coroutine_threadsafe(
                    queue.put(chunk),
                    loop
                )

            asyncio.run_coroutine_threadsafe(
                queue.put(None),
                loop
            )
        except Exception as err:
            ErrorHandler().register(
                category= ErrorCategory.INFERENCE,
                severity=ErrorSeverity.ERROR,
                code="CHAT_PROCESSING_ERROR",
                detail=str(err),
                description="An error has ocurred during text generation.",
                source="producer",
                traceback=traceback.format_exc()
            )

            asyncio.run_coroutine_threadsafe(
                queue.put(None),
                loop
            )

    try:
        while True:
            request = await ws.receive_json()

            if isinstance(request, dict):
                chat = db.get_chat(request['chat_id'])
                if chat is None:
                    chat = db.add_chat(title=request['content'])
                    await websocket_manager.send_json(
                        ws, {
                            "type": "content",
                            "content": {
                                'chat_id': 0,
                                'new_id': chat.id
                            }
                        }
                    )

                db.add_message(
                    chat_id=chat.id,
                    role='user',
                    content=request['content'],
                    attachments=request['attachments']
                )

                cfg = check_cfg_file()

                context = [{
                    'role': 'system',
                    'content': cfg['sys_prt']
                }]

                msgs = db.get_messages(chat.id)

                if msgs is not None and len(msgs) > 0:
                    for m in msgs:
                        context.append({
                            'role': m['role'],
                            'content': m['content'],
                            'attachments': [att['name'] for att in m['attachments']]
                        })

                Thread(
                    target=producer,
                    args=(context,)
                ).start()

                msg = db.add_message(
                    chat_id=chat.id,
                    role='assistant',
                    content='',
                    attachments=[]
                )

                if msg is not None:
                    await websocket_manager.send_json(ws, {
                        'type': "content",
                        'content': msg.model_dump()
                    })
                else:
                    ErrorHandler().register(
                        category=ErrorCategory.DATABASE,
                        severity=ErrorSeverity.WARNING,
                        code="CREATE_MESSAGE_ERROR",
                        detail=f"Unable to create message on chat {chat.id}",
                        description=f"Unable to create message on chat {chat.id}",
                        source="database",
                        traceback=traceback.format_exc()
                    )
                    continue

                resp = ''
                atts = []
                token = 0
                start = time.perf_counter()

                while True:
                    piece = await queue.get()

                    if piece is None:
                        break

                    if piece.content:
                        if len(atts) == 0 and len(piece.attachments) > 0:
                            atts.extend(piece.attachments)

                        resp += piece.content
                        token += len(LlamacppProvider().tokenize(piece.content))
                        delta = time.perf_counter() - start

                        await websocket_manager.send_json(
                            ws, {
                                "type": "content",
                                "content": {
                                    'id': msg.id,
                                    'chat_id': chat.id,
                                    'role': 'assistant',
                                    'status': 'generating',
                                    'content': piece.content,
                                    'attachments': piece.attachments,
                                    'metrics': {
                                        'generated': token,
                                        'time': round(delta, 2),
                                        'tps': round(token / delta, 2)
                                    }
                                }
                            }
                        )

                elapsed = time.perf_counter() - start
                tokens = len(LlamacppProvider().tokenize(resp))

                db.update_message(
                    chat_id=chat.id,
                    msg_id=msg.id,
                    role='assistant',
                    content=resp,
                    attachments=atts
                )

                await websocket_manager.send_json(
                    ws, {
                        "type": "content",
                        "content": {
                            'id': msg.id,
                            'chat_id': chat.id,
                            'role': 'assistant',
                            'status': 'completed',
                            'metrics': {
                                'generated': tokens,
                                'time': round(elapsed, 2),
                                'tps': round(tokens / elapsed, 2)
                            }
                        }
                    }
                )

    except WebSocketDisconnect:
        pass

    finally:
        websocket_manager.disconnect(ws)

@router.get("/uploads/{file_name}")
async def get_file(file_name: str):
    file = db.get_document_by_name(file_name)

    if file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Could not find file {file_name}"
        )

    return FileResponse(
        path=file.uri,
        headers={
            'Attachment-Id': str(file.id),
            'File-Name': file.name
        }
    )

@router.get("/uploads")
async def get_docs():
    return db.get_documents()


@router.post("/uploads")
async def upload_files(
    data: list[UploadFile] = File(...)
):
    data_dir = PATH[0] if PATH[0] else PATH[1]

    uploads_path = os.path.join(data_dir, 'Upload')

    if not os.path.exists(uploads_path):
        os.makedirs(uploads_path, exist_ok=True)

    for file in data:
        filename = file.filename.split(PLATFORM_SLASH)[-1]

        print(f"File name: {filename}")
        print(f"File mime: {file.content_type}")
        print(f"Save into: {uploads_path}")

        file_path = os.path.join(uploads_path, filename)

        file_from_db = db.get_document_by_name(filename)
        if file_from_db:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"'{filename}' already exists"
            )

        try:
            with open(
                file_path,
                'wb'
            ) as buffer:
                shutil.copyfileobj(file.file, buffer)
        except Exception as err:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error while handle file {file.filename} -> {err}"
            ) from err

        saved = db.create_document(
            name=file.filename,
            size=file.size,
            uri=file_path
        )

        if not saved:
            os.remove(file_path)

            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"'{file.filename}' could not be saved"
            )

    return {'detail': "Data received"}

@router.delete("/uploads")
async def delete_file(file_name: str = Body(..., embed=True)):
    file_path = ''
    for d in PATH:
        if not d or not os.path.exists(d):
            continue

        file_path = os.path.join(
            d,
            'Upload',
            file_name.replace(
                '\\' if system().lower() == 'windows' else '/',
                ''
            )
        )

    if os.path.exists(file_path) and os.path.isfile(file_path):
        try:
            os.remove(file_path)

            db.delete_document({
                'name': file_name
            })

            return {'detail': f"File {file_name} deleted"}
        except PermissionError as err:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"File {file_name} has no deletion permission"
            ) from err

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Unable to reach the file {file_name}"
    )

@router.get("/models/{model_type}")
async def get_models(model_type: str):
    models = []
    for d in PATH:
        if not d or not os.path.exists(d):
            continue

        path = os.path.join(d, 'Models', model_type)
        if os.path.isdir(path):
            for i in os.listdir(path):
                dir_path = os.path.join(path, i)
                if os.path.isdir(dir_path) and len(os.listdir(dir_path)) > 0:
                    models.append(i)

    return {'models': models}

@router.get("/config")
async def get_cfg():
    return check_cfg_file()


@router.post("/config")
async def update_cfg(new_cfg: ConfigRequest):
    current_cfg = check_cfg_file()
    updated_cfg = {
        **current_cfg,
        **new_cfg.model_dump()
    }

    write_cfg_file(updated_cfg)

    return {"detail": "Config updated"}

@router.get("/mcp")
async def get_mcp_cfg():
    return _load_mcp_config()

@router.put("/mcp")
async def set_mcp_cfg(new_cfg: MCPConfigRequest):
    server_name = _validate_server_definition(new_cfg.server_def)
    current_cfg = _load_mcp_config()
    servers = current_cfg['mcpServers']

    updated = False

    for index, cur_server in enumerate(servers):
        if not isinstance(cur_server, dict) or len(cur_server) != 1:
            continue

        if next(iter(cur_server)) == server_name:
            servers[index] = new_cfg.server_def
            updated = True

    if not updated:
        servers.append(new_cfg.server_def)

    current_cfg['mcpServers'] = servers
    _save_mcp_config(current_cfg)

    await MCPClientRegistry().warmup()

    return {'detail': "MCP config file updated"}

@router.delete("/mcp")
async def delete_mcp_server(server_name: str = Body(..., embed=True)):
    if not isinstance(server_name, str) or not server_name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="server_name must be a non-empty string"
        )

    mcp_cfg = _load_mcp_config()
    servers = mcp_cfg['mcpServers']
    del_element = None

    for index, element in enumerate(servers):
        if not isinstance(element, dict) or len(element) != 1:
            continue

        if server_name == next(iter(element)):
            del_element = servers.pop(index)
            break

    if del_element is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Element {server_name} does not exist"
        )

    mcp_cfg['mcpServers'] = servers
    _save_mcp_config(mcp_cfg)

    await MCPClientRegistry().warmup()

    return {'detail': f"MCP server {server_name} deleted"}

@router.post("/chat", status_code=status.HTTP_201_CREATED)
async def create_chat():
    result = db.add_chat()
    if result is not None:
        return result

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Chat could not be saved"
    )

@router.patch("/chat/{chat_id}")
async def update_chat(chat_id: int, title: str = Body(..., embed=True)):
    if db.update_chat(chat_id, title) is not None:
        return {"detail": f"Chat {chat_id} tltle modified"}

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Chat could not be modified"
    )

@router.delete("/chat/{chat_id}")
async def delete_chat(chat_id: int):
    if db.delete_chat(chat_id=chat_id):
        return {"detail": "Chat successful deleted"}

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Chat could not be deleted"
    )

@router.get("/chat")
async def get_chats():
    return db.get_chats()

@router.get('/chat/{chat_id}')
async def get_chat(chat_id: int):
    chat = db.get_chat(chat_id)
    if chat is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Could not find chat with id {chat_id}"
        )

    return chat

@router.post("/chat/{chat_id}/message", status_code=status.HTTP_201_CREATED)
async def save_message(chat_id: int, msg: MsgModelRequest):
    result = db.add_message(
        chat_id=chat_id,
        role=msg.role,
        content=msg.content,
        attachments=[]
    )

    if result:
        return result

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Message could not be saved"
    )

@router.get("/chat/{chat_id}/message")
async def get_messages(chat_id: int):
    return db.get_messages(chat_id)

@router.get("/voices")
async def get_voices():
    cfg = check_cfg_file()
    tts_provider_name = cfg.get('tts_provider', 'kitten') # For future implementation

    provider = TTSRegistry().get(tts_provider_name)

    voices = provider.get_voices(cfg.get('tts_model', ''))

    return {'voices': voices}

@router.post("/tts")
async def get_transcription(request: TTSRequest):
    msg = db.get_message(request.chat_id, request.msg_id)
    cfg = check_cfg_file()

    if not msg:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found"
        )

    tts_provider_name = cfg.get('tts_provider', 'kitten')
    tts = TTSRegistry().get(tts_provider_name)

    clean_text = markdown_to_tts(msg.content)

    audio_wav = tts.synthesize(
        text=clean_text,
        voice=cfg.get('voice'),
        speed=cfg.get('tts_speed')
    )

    return Response(
        content=audio_wav.audio,
        media_type="audio/wav"
    )

@router.get("/tts/models")
async def get_tts_models():
    cfg = check_cfg_file()

    tts_provider_name = cfg.get('tts_provider', 'kitten')
    tts = TTSRegistry().get(tts_provider_name)

    models = tts.models

    return {
        'models': models
    }

@router.post("/stt")
async def set_transcription(
    audio: UploadFile = File(...)
):
    cfg = check_cfg_file()
    stt = STTRegistry().get('whispercpp')

    audio_bytes = await audio.read()

    text = stt.transcript(
        stt_model=cfg.get('stt_model', None),
        audio= audio_bytes
    )

    return {'text': text}

@router.get("/stt/models")
async def get_stt_models():
    stt_model_path = os.path.join(
        MODELS_PATH,
        'STT',
        'whisper.cpp' # Make dynamic search for diferent providers
    )

    if not os.path.exists(stt_model_path):
        os.makedirs(stt_model_path, exist_ok=True)

    models = []
    for model_name in os.listdir(stt_model_path):
        models.append(model_name)

    return {'models': models}
