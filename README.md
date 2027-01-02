# Cognium

A local-first agentic platform.

<h3 align=center>Chat Page</h3>
<table>
    <tr>
        <td>
            <img src="assets/chatpage_light.png" width="600">
            <p align="center">Light mode</p>
        </td>
        <td>
            <img src="assets/chatpage_dark.png" width="600">
            <p align="center">Dark mode</p>
        </td>
    </tr>
</table>

<h3 align=center>Configuration Page</h3>
<table>
    <tr>
        <td>
            <img src="assets/configpage_light.png" width="600">
            <p align="center">Light mode</p>
        </td>
        <td>
            <img src="assets/configpage_dark.png" width="600">
            <p align="center">Dark mode</p>
        </td>
    </tr>
</table>

Cognium is a local-first AI assistant platform designed to run LLM inference, manage conversational context, and execute agentic workflows using locally hosted models and tools.

## Features

- Local LLM inference
- OpenAI-compatible API inference (local models, hosted APIs and gateways)
- Chat history
- Streaming responses
- PostgreSQL integration
- Configurable inference parameters
- Attachments upload support
    - Raw text files
    - PDF (only text)
    - Image (PNG, JPG, JPEG)
    - Video (MP4; stored and referenced as an attachment; video frames are not decoded)
- Tool calls support
    - Summarize
    - RAG
    - Web search
    - Web fetch
    - MCP tools (auto discovery and execution) [EXPERIMENTAL]
- Agentic capabilities
- LTM (Long-Term Memory) [EXPERIMENTAL]
- Image generation
- Text-to-Speech support
- Speech-to-Text support (Only on localhost)
- MCP protocol support (only stdio) [EXPERIMENTAL]

## `DATA` Directory Structure

```text
DATA
|-- Config
|    |-- config.json
|    |-- mcp_config.json
|-- Generated
|-- Models
|    |-- Embedding
|    |    |-- model_name
|    |        |-- model_name.gguf
|    |-- Image
|    |    |-- model_name
|    |        |-- model_name.gguf
|    |-- STT
|    |    |-- whisper.cpp
|    |        |-- checkpoint_name
|    |            |-- checkpoint_name.bin
|    |-- Text
|    |    |-- model_name
|    |        |-- model_name.gguf
|    |        |-- mmproj_model_name.gguf
|    |-- TTS
|        |-- Kitten
|-- Upload
```

- **Config**: Stores the application configuration.
    - **config.json**: Inference-related configuration.
    - **mcp_config.json**: Registry of MCP servers.
- **Generated**: Stores application-generated content.
- **Models**: Models directory.
    - **Embedding**: Embedding models directory (used in RAG tool).
    - **Image**: Image generation models (used on image_generation tool).
    - **STT**: Speech-to-Text related models.
    - **Text**: Text and multimodal LLM models.
    - **TTS**: Text-to-Speech related models (for now only KittenTTS blobs).
- **Upload**: User-uploaded files.

The `DATA` directory is automatically created, but a custom path can be configured using the `DATA_PATH` variable in `.env` file.

## `.env` Structure

- **`DATA_PATH`**: Custom `DATA` path.
- **`DB_HOST`**: Database host. (Default is localhost)
- **`DB_PORT`**: Database port. The Docker database is published only on `127.0.0.1`. (Default is 5432)
- **`DB_NAME`**: Database name. (Default is chat)
- **`DB_USER`**: Database user. The installer generates `cognium` by default.
- **`DB_PASSWORD`**: Database password. The installer generates a random password when creating a new `.env`.
- **`DB_PERSISTENT`**: Enables persistent PostgreSQL storage. When disabled, the application uses SQLite. (Default is true)
- **`DB_ECHO`**: Defines database log messages. (Default is false)
- **`DB_SQLITE_MODE`**: SQLite mode when `DB_PERSISTENT` is false. Use `memory` for an in-memory database or `file` for a local SQLite file with WAL. (Default is memory)
- **`DB_SQLITE_PATH`**: Optional path for the SQLite file when `DB_SQLITE_MODE=file`. (Default is `DATA/cognium.sqlite`)
- **`EMBEDDING_DIM`**: Embedding vector dimension used by the database schema. It must match the selected embedding model. (Default is 1024)
- **`OPENAI_API_KEY`**: Optional API key for the default OpenAI-compatible profile. The variable name can be changed per profile with `llm_providers.<name>.api_key_env`; keys are only read from the environment and are never stored in `config.json`.

## LLM providers

- `llm_provider` selects the text inference provider. It can be `llamacpp` (default) or the name of an OpenAI-compatible profile configured in `llm_providers`.
- The model used for each chat turn is sent by the client in the WebSocket payload alongside the prompt (`model` field). It is not stored as a global setting in `config.json`; legacy `llm_model` entries are ignored and removed on the next config write.
- OpenAI-compatible profiles talk to any `/chat/completions` API, including OpenAI, llama.cpp `llama-server`, Ollama's OpenAI-compatible endpoint and LM Studio.
- Each profile supports `base_url`, `api_key_env`, `timeout`, `model`, `models`, `capabilities`, `extra_headers`, `extra_body` and `verify_ssl`.
- Capabilities are explicit. `streaming`, `tools`, `tool_choice`, `vision`, `response_format`, `max_completion_tokens` and `list_models` prevent the provider from sending features that a server may not implement. When streaming is disabled, the provider falls back to a non-streaming request.
- Image attachments are sent as multimodal `image_url` parts only when `capabilities.vision` is enabled and the selected model is allowed by `capabilities.vision_models`.
- `GET /models/providers/{type}` lists registered providers for a model type; `GET /models/{type}?provider=<name>` lists models from a provider that supports remote discovery or explicit `models`.

Example `config.json` profiles:

```json
{
  "llm_provider": "lmstudio",
  "llm_providers": {
    "openai": {
      "base_url": "https://api.openai.com/v1",
      "api_key_env": "OPENAI_API_KEY",
      "timeout": 300,
      "capabilities": {
        "streaming": true,
        "tools": true,
        "tool_choice": true,
        "vision": false,
        "response_format": true,
        "list_models": true
      }
    },
    "llama-server": {
      "base_url": "http://127.0.0.1:8080/v1",
      "timeout": 120,
      "model": "local-model",
      "capabilities": {
        "streaming": true,
        "tools": false,
        "tool_choice": false,
        "vision": false,
        "response_format": false,
        "list_models": false
      }
    },
    "ollama": {
      "base_url": "http://127.0.0.1:11434/v1",
      "timeout": 120,
      "model": "qwen2.5-coder"
    },
    "lmstudio": {
      "base_url": "http://127.0.0.1:1234/v1",
      "timeout": 120
    }
  }
}
```

## Database notes
- `SQLModel.metadata.create_all()` creates missing tables but does not migrate existing schemas.
- Changing `EMBEDDING_DIM` or adding constraints such as the unique chunk `(document_id, index)` requires recreating the database or applying a manual migration.
- In PostgreSQL, vector indexes are created at startup when possible; a failed index creation is logged but does not prevent startup.

## Requirements
- Docker and Docker-compose (for PostgreSQL)
- Python >= 3.12, < 3.14

## Security notes
- `start.py` runs the backend and PostgreSQL on `127.0.0.1`; keep the application local unless you add an authentication proxy.
- HTTP state-changing requests and WebSocket connections are validated against their local `Origin`/`Host`.
- Uploads are limited to supported text, PDF, image and MP4 extensions, with a 100 MB per-file limit. Audio uploads are limited to 25 MB and must be 16-bit PCM WAV.
- MCP servers execute local commands. Only add trusted servers to `mcp_config.json`.
- Generated frontend downloads are extracted with path-traversal protection, but you should still verify the release artifact when auditing an installation.

## Installation
1. Clone this repository.

2. Install project dependencies:

If you want to compile for a specific inference backend, use:

```bash
export CMAKE_ARGS="[YOUR_COMPILER_ARGUMENTS]"
```
then run the installer.

```bash
python install.py
```

The installation script performs the following steps:

1. Create a Python virtual environment (recommended Python is 3.12)
inside project's root directory.

2. Create an initial .env file with default configuration
parameters inside project's root directory

3. Install all dependencies inside [requirements.txt](backend/requirements.txt) file. (Depending on your choice and hardware, you will need external tools to compile some dependencies.)

4. Download and extract the [frontend](https://github.com/yorha-dev/cognium_frontend) inside a created directory tree (`frontend/web`)

## Running
Start the application:

```bash
python start.py
```

`start.py` will:

1. Verify if there is a functional `.venv`; If not, it will call `install.py`.

2. Verify if there is an `index.html` inside `frontend/web`; If not, it will call a function to create directory tree, download and unpack the download artifact inside `frontend/web`.

3. Verify `DB_PERSISTENT` inside `.env` and initialize (download, if not) PostgreSQL container; If `.env` not exists or `DB_PERSISTENT` returns false, this step will be skipped.

4. Start the program.

Once it starts, open your browser at:

http://localhost:8000

## Dependencies
- [SQLModel](https://sqlmodel.tiangolo.com/)
- [psycopg](https://pypi.org/project/psycopg/)
- [pgvector](https://pypi.org/project/pgvector/0.1.6/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- [stable-diffusion-cpp-python](https://github.com/william-murray1204/stable-diffusion-cpp-python)
- [python-dotenv](https://pypi.org/project/python-dotenv/)
- [pymupdf](https://pypi.org/project/pymupdf/)
- [ddgs](https://pypi.org/project/ddgs/)
- [trafilatura](https://pypi.org/project/trafilatura/)
- [kittentts](https://github.com/KittenML/KittenTTS)
- [pywhispercpp](https://github.com/absadiki/pywhispercpp)
- [mcp](https://pypi.org/project/mcp/)
