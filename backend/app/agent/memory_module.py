import json
import logging
from os import path

import database as db
from config import PLATFORM_SLASH, check_cfg_file
from providers import AIProvider, AIRegistry

logger = logging.getLogger(__name__)


class AgentMemory:
    _provider: AIProvider | None = None
    _embedder: AIProvider | None = None
    _emb_model_name = ""

    def __init__(self, provider: AIProvider):
        self._provider = provider
        self._embedder = AIRegistry().get("embedding")
        from_cfg_file = check_cfg_file()
        owner = from_cfg_file.get("memory_owner", "default")
        self._owner = owner.strip() if isinstance(owner, str) and owner.strip() else "default"

        try:
            top_k = int(from_cfg_file.get("memory_top_k", 5))
        except (TypeError, ValueError):
            top_k = 5

        self._top_k = max(1, min(top_k, 50))

        try:
            max_chars = int(from_cfg_file.get("max_memory_chars", 1000))
        except (TypeError, ValueError):
            max_chars = 1000

        self._max_memo_chars = max(50, max_chars)

        try:
            min_chars = int(from_cfg_file.get("memory_min_chars", 12))
        except (TypeError, ValueError):
            min_chars = 12

        self._memory_min_chars = max(0, min_chars)

        if from_cfg_file.get("embedding_model"):
            self._emb_model_name = from_cfg_file["embedding_model"]
        else:
            # The text model is loaded lazily. Resolve this fallback only
            # when an embedding is actually requested.
            llamacpp = AIRegistry().get("llamacpp")
            model_path = llamacpp.get_model_path() if llamacpp is not None else None

            if model_path:
                self._emb_model_name = path.dirname(model_path).split(PLATFORM_SLASH)[-1]

    def _get_embedder(self) -> AIProvider:
        embedder = self._embedder

        if embedder is None:
            raise RuntimeError("Embedding provider is not registered")

        return embedder

    def _resolve_embedding_model(self) -> str:
        self._get_embedder()

        if not self._emb_model_name:
            llamacpp = AIRegistry().get("llamacpp")
            model_path = llamacpp.get_model_path() if llamacpp is not None else None

            if not model_path:
                raise RuntimeError("embedding_model is not configured and no text model is loaded")

            self._emb_model_name = path.dirname(model_path).split(PLATFORM_SLASH)[-1]

        return self._emb_model_name

    def decide_to_memorize(self, messages: list[dict], model_name: str, **cfg) -> None:
        if not messages:
            return

        user_text = " ".join(
            str(message.get("content") or "")
            for message in messages
            if message.get("role") == "user"
        ).strip()

        if len(user_text) < self._memory_min_chars:
            logger.debug("skipping memorization: conversation is too short")
            return

        ctx = [
            {
                "role": "system",
                "content": """
            You are the memory decision component of an autonomous agent.
            Your job is to determine whether the conversation contains information
            that is useful to remember in future conversations.

            Only memorize information that is:
            - relevant beyond the current conversation;
            - useful for understanding the user, their preferences, projects,
            goals, knowledge, or recurring behavior;
            - sufficiently explicit and reliable.

            Do NOT memorize:
            - casual conversation;
            - temporary information;
            - greetings or acknowledgements;
            - information that is only relevant to the current task;
            - guesses or assumptions about the user.

            If there is information worth remembering, transform it into a concise,
            self-contained atomic memory that can be understood without the original conversation.
            You must select EXACTLY ONE action.
            Return only one JSON object:
            {
                "memo": "<memory_string>"
            }
            If there is no information to memorize, use:
            {
                "memo": null
            }
            """,
            }
        ]

        if messages[0].get("role") == "system":
            ctx.extend(messages[1:])
        else:
            ctx.extend(messages)

        provider = self._provider

        if provider is None:
            raise RuntimeError("Text model provider is not registered")

        response = provider.generate(
            model_name=model_name,
            messages=ctx,
            response_format={"type": "json_object"},
            stream=False,
            **cfg,
        )

        resp_obj = json.loads(response.content["content"])

        if not isinstance(resp_obj, dict):
            raise ValueError("Memory decision must be a JSON object")

        if resp_obj.get("memo") is not None:
            used_model = self._resolve_embedding_model()
            memo = resp_obj["memo"]

            if not isinstance(memo, str) or not memo.strip():
                raise ValueError("Memory memo must be a non-empty string")

            memo = self._clamp_memo(memo.strip())

            embedder = self._get_embedder()
            embed_query = embedder.generate(used_model, text=memo)

            # Search for similar memories in the same embedding space and owner
            mem_result = db.search_memory(
                embed_query,
                top_k=self._top_k,
                used_model=used_model,
                owner=self._owner,
            )

            if mem_result:
                # Use LLM to compare memories and see if memory will be created, updated or ignored
                decision = self.compare_memories(memo, mem_result, model_name, **cfg)

                json_obj = json.loads(decision)

                if not isinstance(json_obj, dict):
                    raise ValueError("Memory comparison must be a JSON object")

                action = json_obj.get("action")
                content = json_obj.get("content")

                if not isinstance(action, str):
                    raise ValueError("Memory comparison action is required")

                action = action.strip().lower()

                # Ignore possible memory
                if action == "ignore":
                    return

                if not isinstance(content, list):
                    raise ValueError("Memory comparison content must be a list")

                # Update an existing conflitant memory
                if action == "update":
                    for m in content:
                        if not isinstance(m, dict):
                            raise ValueError("Invalid memory update")

                        mem_id = m.get("mem_id")
                        new_content = m.get("new_content")

                        if mem_id is None or not isinstance(new_content, str):
                            raise ValueError("Invalid memory update")

                        new_content = self._clamp_memo(new_content.strip())

                        if not new_content:
                            raise ValueError("Invalid memory update")

                        embedding = embedder.generate(used_model, text=new_content)

                        modded = db.update_memory(
                            mem_id=mem_id,
                            content=new_content,
                            embedding=embedding,
                            used_model=used_model,
                            owner=self._owner,
                        )

                        if modded is None:
                            raise ValueError(f"Memory {mem_id} not found")

                        logger.info("memory updated id=%s", modded.id)

                # Create a new batch of memories
                elif action == "create":
                    for m in content:
                        if not isinstance(m, str) or not m.strip():
                            raise ValueError("Invalid memory content")

                        m = self._clamp_memo(m.strip())

                        if not m:
                            raise ValueError("Invalid memory content")

                        embedding = embedder.generate(used_model, text=m)

                        saved = db.create_memory(
                            content=m,
                            embedding=embedding,
                            used_model=used_model,
                            owner=self._owner,
                        )

                        if saved is None:
                            raise ValueError("Failed to save memory")

                        logger.info("memory created id=%s", saved.id)

                else:
                    raise ValueError(f"Unsupported memory action: {action}")
            else:
                # Create a new memory if there is no saved memory
                saved = db.create_memory(
                    content=memo,
                    embedding=embed_query,
                    used_model=used_model,
                    owner=self._owner,
                )

                if saved is None:
                    raise ValueError("Failed to save memory")

                logger.info("memory created id=%s", saved.id)

    def _clamp_memo(self, memo: str) -> str:
        if len(memo) <= self._max_memo_chars:
            return memo

        return memo[: self._max_memo_chars].rstrip()

    def compare_memories(self, new_mem: str, memories: list, model_name: str, **cfg):
        mem_content = [{"memo_id": mem.id, "content": mem.content} for mem in memories]

        ctx = [
            {
                "role": "system",
                "content": """
            Your job is to compare memories and find if a memory is conflitant with the new one.
            You will decide if a memory must be UPDATED, CREATED or IGNORED.
            Avoid redundant memories and normalize or decompose to be an
            atomic memory or batch of memories if necessary.
            If CREATE or UPDATE is chosen, certify that memory is
            auto-suficient and is not redundant compared with existing
            memories.
            Return ONLY valid JSON object:
            If update was chosen, use:
            {
                "action": "update",
                "content": [
                    {
                        "mem_id": "<memory_id>",
                        "new_content": "<new_memory>"
                    },
                    ...
                ]
            }
            If create is chosen, use:
            {
                "action": "create",
                "content": [
                    "<new_memory>",
                    ...
                ]
            }
            If memory is ignored, use:
            {
                "action": "ignore",
                "content": null
            }
            """,
            }
        ]

        ctx.append(
            {
                "role": "user",
                "content": f"""
            <new_memory>{new_mem}</new_memory>
            <current_memories>
            {json.dumps(mem_content, ensure_ascii=False)}
            </current_memories>
            """,
            }
        )

        provider = self._provider

        if provider is None:
            raise RuntimeError("Text model provider is not registered")

        decision = provider.generate(
            model_name=model_name,
            messages=ctx,
            response_format={"type": "json_object"},
            stream=False,
            **cfg,
        )

        return decision.content["content"]

    def memory_retrieval(self, query: str):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Memory retrieval query must be a non-empty string")

        used_model = self._resolve_embedding_model()
        embedder = self._get_embedder()
        embed_query = embedder.generate(used_model, text=query)

        # Retrieve memories from db using the active embedding model and owner only
        memories = db.search_memory(
            embed_query,
            top_k=self._top_k,
            used_model=used_model,
            owner=self._owner,
        )

        return json.dumps(
            {
                "metadata": {"query": query},
                "content": [{"mem_id": mem.id, "text": mem.content} for mem in memories],
            }
        )
