import base64
import io
import os
import threading
import traceback
from collections import OrderedDict
from typing import override

import llama_cpp.llama_chat_format as lcf
from config import (
    EMBEDDING_DIM,
    MODELS_PATH,
    VISION_IMAGE_CACHE_SIZE,
    VISION_IMAGE_MAX_BYTES,
    VISION_IMAGE_MAX_DIMENSION,
    check_cfg_file,
)
from database import get_documents_by_names
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from llama_cpp import Llama
from PIL import Image, ImageOps

from providers.ai_provider import AIProvider, ModelResponse

_vision_image_cache: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_vision_image_cache_lock = threading.Lock()


class LlamacppProvider(AIProvider):
    _instance = None
    _supports_vision = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            return cls._instance

        return cls._instance

    def __init__(self):
        # __init__ runs again for a singleton on every construction; do not
        # reset vision support while a model is already loaded.
        if not getattr(self, "_initialized", False):
            self._supports_vision = False
            self._initialized = True

    def _load_mmproj(self):
        model_dir = os.path.dirname(self._model_path or "")

        if not model_dir or not os.path.isdir(model_dir):
            return None

        for file_name in sorted(os.listdir(model_dir)):
            if "mmproj" in file_name.lower() and file_name.lower().endswith(".gguf"):
                return os.path.join(model_dir, file_name)

        return None

    def _load_chat_handler(self):
        model_path = (self._model_path or "").lower()
        mmproj_path = self._load_mmproj()

        self._supports_vision = False

        if not mmproj_path:
            return None

        handlers = (
            ("qwen2.5-vl", lcf.Qwen25VLChatHandler),
            ("llava-v1.5", lcf.Llava15ChatHandler),
            ("llava-v1.6", lcf.Llava16ChatHandler),
            ("moondream2", lcf.MoondreamChatHandler),
            ("nanollava", lcf.NanoLlavaChatHandler),
            ("llama-3-vision-alpha", lcf.Llama3VisionAlphaChatHandler),
            ("minicpm-v-2.6", lcf.MiniCPMv26ChatHandler),
            ("gemma-4", lcf.Gemma4ChatHandler),
            ("mtmd", lcf.MTMDChatHandler),
        )

        for marker, handler_class in handlers:
            if marker in model_path:
                self._supports_vision = True
                return handler_class(clip_model_path=mmproj_path, verbose=False)

        return None

    @override
    def _load(self, **config) -> None:
        temp_path = os.path.join(MODELS_PATH, "Text", self._model_name)

        if not os.path.isdir(temp_path):
            raise FileNotFoundError(f"Text model directory not found: {temp_path}")

        files = sorted(
            file
            for file in os.listdir(temp_path)
            if file.lower().endswith(".gguf")
            and "mmproj" not in file.lower()
            and "mtp" not in file.lower()
        )

        if not files:
            raise FileNotFoundError(f"No GGUF model found in {temp_path}")

        selected_file = files[0]

        for file in files:
            if self._model_name.lower() in file.lower():
                selected_file = file
                break

        self._model_path = os.path.join(temp_path, selected_file)
        chat_handler = self._load_chat_handler()

        self._model = Llama(
            model_path=self._model_path,
            chat_handler=chat_handler,
            chat_format=None,
            verbose=False,
            n_gpu_layers=config.get("n_gpu_layers", -1),
            flash_attn=config.get("flash_attn", False),
            n_ctx=config.get("n_ctx", 8192),
        )

    @staticmethod
    def _attachment_name(attachment) -> str:
        if isinstance(attachment, dict):
            return str(attachment.get("name", ""))

        return str(attachment)

    def format_ctx(self, ctx) -> list:
        messages = []
        vision = self._supports_vision
        cfg = check_cfg_file()
        history_images = bool(cfg.get("vision_history_images", False))

        last_user_index = -1

        for index, msg in enumerate(ctx):
            if msg.get("role", "user") == "user":
                last_user_index = index

        image_names: list[str] = []

        if vision:
            for index, msg in enumerate(ctx):
                if not (history_images or index == last_user_index):
                    continue

                for att in msg.get("attachments") or []:
                    att_name = self._attachment_name(att)
                    extension = att_name.rsplit(".", 1)[-1].lower()

                    if extension in ("jpeg", "jpg", "png") and att_name not in image_names:
                        image_names.append(att_name)

        documents = get_documents_by_names(image_names)
        documents_by_name = {document.name: document for document in documents}

        for index, msg in enumerate(ctx):
            atts = msg.get("attachments") or []
            att_names = [self._attachment_name(att) for att in atts]
            att_names = [name for name in att_names if name]
            content = str(msg.get("content") or "")
            att_str = ""
            extra_fields = {}

            for field_name in ("tool_calls", "tool_call_id", "name"):
                if msg.get(field_name):
                    extra_fields[field_name] = msg[field_name]

            if vision:
                message = {"role": msg.get("role", "user"), "content": [], **extra_fields}
                include_images = history_images or index == last_user_index

                for att_name in att_names:
                    extension = att_name.rsplit(".", 1)[-1].lower()

                    if extension in ("jpeg", "jpg", "png"):
                        att = documents_by_name.get(att_name)

                        if include_images and att and msg.get("role") == "user":
                            message["content"].append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": self._convert_img_2_base64(att.uri)},
                                }
                            )
                        else:
                            att_str += f"<attachment>{att_name}</attachment>\n"
                    else:
                        att_str += f"<attachment>{att_name}</attachment>\n"

                message["content"].append({"type": "text", "text": att_str + content})

                messages.append(message)
            else:
                if att_names:
                    att_str = "<attachment>\n"
                    att_str += "\n".join(att_names)
                    att_str += "</attachment>\n"

                messages.append(
                    {
                        "role": msg.get("role", "user"),
                        "content": att_str + content,
                        **extra_fields,
                    }
                )

        return messages

    def _convert_img_2_base64(self, img_path: str) -> str:
        extension = img_path.rsplit(".", 1)[-1].lower()
        mime_type = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png"}.get(extension)

        if mime_type is None:
            raise ValueError(f"Unsupported image type: {extension}")

        stat = os.stat(img_path)
        cache_key = (os.path.abspath(img_path), stat.st_size, stat.st_mtime_ns)

        with _vision_image_cache_lock:
            cached = _vision_image_cache.get(cache_key)

            if cached is not None:
                _vision_image_cache.move_to_end(cache_key)
                return cached

        try:
            with Image.open(img_path) as image:
                processed = ImageOps.exif_transpose(image)
                needs_resize = (
                    processed.width > VISION_IMAGE_MAX_DIMENSION
                    or processed.height > VISION_IMAGE_MAX_DIMENSION
                    or stat.st_size > VISION_IMAGE_MAX_BYTES
                )

                if needs_resize:
                    processed.thumbnail(
                        (VISION_IMAGE_MAX_DIMENSION, VISION_IMAGE_MAX_DIMENSION),
                        Image.Resampling.LANCZOS,
                    )

                    buffer = io.BytesIO()

                    if mime_type == "jpeg":
                        processed.convert("RGB").save(buffer, format="JPEG", quality=85)
                    else:
                        processed.save(buffer, format="PNG")

                    image_bytes = buffer.getvalue()
                else:
                    with open(img_path, "rb") as img:
                        image_bytes = img.read()
        except OSError as err:
            raise ValueError(f"Failed to process image: {err}") from err

        b64_data = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:image/{mime_type};base64,{b64_data}"

        with _vision_image_cache_lock:
            _vision_image_cache[cache_key] = data_url
            _vision_image_cache.move_to_end(cache_key)

            while len(_vision_image_cache) > VISION_IMAGE_CACHE_SIZE:
                _vision_image_cache.popitem(last=False)

        return data_url

    @property
    def name(self) -> str:
        return "llamacpp"

    def tokenize(self, data: str) -> list[int]:
        with self._get_model_lock():
            if not self._model_path or not self._model_name:
                raise RuntimeError("Model not loaded")

            if not self._model:
                self.load_model(self._model_name)

            model = self._model

            if model is None:
                raise RuntimeError("Model not loaded")

            try:
                return list(model.tokenize(text=data.encode()))
            except Exception as err:
                ErrorHandler().register(
                    category=ErrorCategory.INFERENCE,
                    severity=ErrorSeverity.ERROR,
                    code="TOKENIZER_ERROR",
                    detail=str(err),
                    description="Error on tokenizer.",
                    source="llamacpp_provider",
                    traceback=traceback.format_exception(err),
                )

                raise

    def _stream_generator(self, stream):
        for chunk in stream:
            content = chunk["choices"][0]

            yield ModelResponse(
                content_type="text",
                metadata={"finish_reason": content["finish_reason"]},
                content=content["delta"].get("content", None),
            )

    def _generate_stream(self, messages: list, **config):
        with self._get_model_lock():
            model = self._model

            if model is None:
                raise RuntimeError("Model not loaded")

            response = model.create_chat_completion(
                messages=messages,
                tools=config.get("tools", []),
                tool_choice=config.get("tool_choice", "none"),
                response_format=config.get("response_format"),
                max_tokens=config.get("max_tokens", -1),
                temperature=config.get("temp", 0.8),
                top_k=config.get("top_k", 40),
                top_p=config.get("top_p", 0.95),
                min_p=config.get("min_p", 0.05),
                stream=True,
            )

            yield from self._stream_generator(response)

    @override
    def generate(self, model_name, **config):
        self.load_model(model_name, **config)

        messages = self.format_ctx(config.get("messages", []))
        streaming = config.get("stream", True)

        if streaming:
            # ``messages`` was already normalized above. Do not forward the
            # original value as a keyword argument as well.
            stream_config = dict(config)
            stream_config.pop("messages", None)

            return self._generate_stream(messages, **stream_config)

        with self._get_model_lock():
            model = self._model

            if model is None:
                raise RuntimeError("Model not loaded")

            response = model.create_chat_completion(
                messages=messages,
                tools=config.get("tools", []),
                tool_choice=config.get("tool_choice", "none"),
                response_format=config.get("response_format"),
                max_tokens=config.get("max_tokens", -1),
                temperature=config.get("temp", 0.8),
                top_k=config.get("top_k", 40),
                top_p=config.get("top_p", 0.95),
                min_p=config.get("min_p", 0.05),
                stream=False,
            )

            return ModelResponse(content_type="text", content=response["choices"][0]["message"])


class LlamacppEmbedProvider(AIProvider):
    _instance = None
    model_type = "embedding"

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            return cls._instance

        return cls._instance

    @override
    def _load(self, **config) -> None:
        # Generation parameters such as ``text`` are not model construction
        # parameters and must not be forwarded to llama.cpp.
        model_config = {key: value for key, value in config.items() if key != "text"}

        temp_path = os.path.join(MODELS_PATH, "Embedding", self._model_name)

        if not os.path.isdir(temp_path):
            raise FileNotFoundError(f"Embedding model directory not found: {temp_path}")

        files = sorted(
            file
            for file in os.listdir(temp_path)
            if file.lower().endswith(".gguf") and "mmproj" not in file.lower()
        )

        if not files:
            raise FileNotFoundError(f"No GGUF model found in {temp_path}")

        # Prefer an explicitly named embedding model when available.
        selected_file = files[0]

        for file in files:
            if "embedding" in file.lower():
                selected_file = file
                break

        self._model_path = os.path.join(temp_path, selected_file)

        self._model = Llama(
            model_path=self._model_path, embedding=True, verbose=False, **model_config
        )

    @property
    def name(self) -> str:
        return "embedding"

    @override
    def generate(self, model_name, **config):
        self.load_model(model_name, **config)

        with self._get_model_lock():
            model = self._model

            if model is None:
                raise RuntimeError("Model not loaded")

            embeddings = model.create_embedding(config.get("text"))

        embedding = embeddings["data"][0]["embedding"]

        if len(embedding) != EMBEDDING_DIM:
            raise ValueError(
                f"Embedding model returned {len(embedding)} dimensions; "
                f"database expects {EMBEDDING_DIM}"
            )

        return embedding

    def generate_batch(self, model_name, texts: list[str], **config):
        self.load_model(model_name, **config)

        with self._get_model_lock():
            model = self._model

            if model is None:
                raise RuntimeError("Model not loaded")

            embeddings = model.create_embedding(list(texts))

        data = embeddings.get("data", [])

        if len(data) != len(texts):
            raise ValueError("Embedding model returned an unexpected number of vectors")

        result = []

        for item in data:
            embedding = item["embedding"]

            if len(embedding) != EMBEDDING_DIM:
                raise ValueError(
                    f"Embedding model returned {len(embedding)} dimensions; "
                    f"database expects {EMBEDDING_DIM}"
                )

            result.append(embedding)

        return result
