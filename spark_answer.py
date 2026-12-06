"""Discover local Chat Completions models and bind one concrete ID to each answer."""
from __future__ import annotations

import asyncio
import json
import secrets
from dataclasses import dataclass, field, replace
import os
import threading
from time import monotonic
from urllib.parse import urlsplit

import httpx
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from openai import AsyncOpenAI, NotFoundError, OpenAI
from openai.types.chat import ChatCompletion

from spark_model_ids import SPARK_MODEL, is_spark_model, spark_model_id, spark_model_key


class SparkSelectionError(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"spark_{reason}")


@dataclass(frozen=True)
class _Catalog:
    ids: tuple[str, ...] = ()
    auto: str | None = None
    expires: float = 0.0
    generation: int = 0

    def resolve(self, selection: str) -> str:
        if not is_spark_model(selection):
            raise SparkSelectionError("invalid_selection")
        if not self.ids:
            raise SparkSelectionError("unavailable")
        pinned = spark_model_id(selection)
        if pinned in self.ids:
            return pinned
        if len(self.ids) == 1:
            return self.ids[0]
        if pinned is None and self.auto in self.ids:
            return self.auto
        raise SparkSelectionError("choose_model")


@dataclass
class SparkAnswerProvider:
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)
    _client: AsyncOpenAI | None = field(default=None, init=False, repr=False)
    _snapshot: _Catalog = field(default_factory=_Catalog, init=False, repr=False)
    _catalog_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    _tool_checks: dict = field(default_factory=dict, init=False, repr=False)
    _tool_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    @property
    def catalog_generation(self):
        return self._snapshot.generation

    @classmethod
    def from_environment(cls) -> SparkAnswerProvider | None:
        base_url = os.getenv("SPARK_BASE_URL", "").strip()
        try:
            parts = urlsplit(base_url)
            if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username
                    or parts.password or parts.query or parts.fragment):
                return None
        except ValueError:
            return None
        # Never inherit a cloud key when the local server accepts anonymous requests.
        return cls(base_url, os.getenv("SPARK_API_KEY", "").strip() or "local")

    def _sync_client(self, timeout: float) -> OpenAI:
        return OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=timeout,
                      max_retries=0, organization="", project="",
                      http_client=httpx.Client(trust_env=False, follow_redirects=False))

    def _read_ids(self) -> tuple[str, ...]:
        with self._sync_client(timeout=4) as client:
            page = client.models.list()
            if getattr(page, "has_more", False) or not isinstance(page.data, list) or len(page.data) > 256:
                raise ValueError("incomplete_spark_catalog")
            ids = set()
            for model in page.data:
                # Validate every ID before treating a singleton as authoritative.
                spark_model_key(model.id)
                ids.add(model.id)
            return tuple(sorted(ids))

    def _catalog(self, rejected: _Catalog | None = None) -> _Catalog:
        # One immutable snapshot is shared by SDK calls and synchronous worker threads.
        with self._catalog_lock:
            current = self._snapshot
            if monotonic() < current.expires and current is not rejected:
                return current
            try:
                ids = self._read_ids()
            except Exception:
                ids = ()
            auto = current.auto
            if len(ids) == 1:
                auto = ids[0]
            elif ids and auto not in ids:
                auto = None
            generation = current.generation + (ids != current.ids)
            self._snapshot = _Catalog(ids, auto, monotonic() + (60 if ids else 5), generation)
            return self._snapshot

    async def _current(self) -> _Catalog:
        current = self._snapshot
        if monotonic() < current.expires:
            return current
        return await asyncio.to_thread(self._catalog)

    async def catalog(self) -> tuple[str, ...]:
        return (await self._current()).ids

    async def resolve(self, selection: str = SPARK_MODEL) -> str:
        return (await self._current()).resolve(selection)

    def cached_model(self, selection: str = SPARK_MODEL) -> str | None:
        snapshot = self._snapshot
        if monotonic() < snapshot.expires:
            try:
                return snapshot.resolve(selection)
            except SparkSelectionError:
                pass
        return None

    def async_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key,
                                       timeout=90, max_retries=0, organization="", project="",
                                       http_client=httpx.AsyncClient(trust_env=False, follow_redirects=False))
        return self._client

    def cached_tools_available(self, selection: str = SPARK_MODEL) -> bool | None:
        model = self.cached_model(selection)
        result = self._tool_checks.get(model)
        if result is not None and result[1] > monotonic() and result[2] == self.catalog_generation:
            return result[0]
        return None

    async def _tool_probe(self, model: str) -> bool:
        value = str(1000 + secrets.randbelow(9000))
        schema = {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}
        tool = {"type": "function", "function": {"name": "check_value", "parameters": schema}}
        # Only inspect the proposed call. Never register or execute a tool during qualification.
        request = dict(model=model, tools=[tool], max_tokens=160, timeout=10, temperature=0,
                       messages=[{"role": "user", "content": f"Call check_value with the string {value}."}])
        for fast in (False, True):
            opts = {"reasoning_effort": "none"} if fast else {}
            result = await self.async_client().chat.completions.create(**request, **opts)
            if result.model != model or not result.choices:
                return False
            choice = result.choices[0]
            if choice.finish_reason == "length" and not fast:
                continue
            calls = choice.message.tool_calls or []
            if (len(calls) != 1 or calls[0].type != "function"
                    or calls[0].function.name != "check_value"):
                return False
            try:
                return json.loads(calls[0].function.arguments) == {"value": value}
            except (ValueError, TypeError):
                return False
        return False

    async def tools_available(self, selection: str = SPARK_MODEL) -> bool:
        try:
            model = await self.resolve(selection)
            try:
                return await self._tools_for_model(model)
            except NotFoundError:
                await self.refresh_missing(model)
                replacement = await self.resolve(selection)
                return replacement != model and await self._tools_for_model(replacement)
        except (SparkSelectionError, NotFoundError):
            return False

    async def _tools_for_model(self, model: str) -> bool:
        async with self._tool_lock:
            now = monotonic()
            generation = self.catalog_generation
            self._tool_checks = {k: v for k, v in self._tool_checks.items()
                                 if now < v[1] and v[2] == generation}
            if model in self._tool_checks:
                return self._tool_checks[model][0]
            try:
                available = await self._tool_probe(model)
            except NotFoundError:
                raise  # let the request refresh discovery before a model is bound
            except Exception:
                available = False
            self._tool_checks[model] = (available, monotonic() + (900 if available else 60), generation)
            return available

    def agents_model(self, selection: str = SPARK_MODEL, *, native_options=None) -> OpenAIChatCompletionsModel:
        return _SparkAgentModel(self, selection, native_options)

    def plain_completion(self, prompt: str, max_tokens: int, selection: str = SPARK_MODEL) -> ChatCompletion:
        current = self._catalog()
        wire_id = current.resolve(selection)
        with self._sync_client(timeout=90) as client:
            options = dict(messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens)
            try:
                result = client.chat.completions.create(model=wire_id, **options)
            except NotFoundError:
                replacement = self._catalog(rejected=current).resolve(selection)
                if replacement == wire_id:
                    raise
                wire_id = replacement
                result = client.chat.completions.create(model=wire_id, **options)
            if result.model != wire_id:
                raise ValueError("spark_model_mismatch")
            return result

    async def refresh_missing(self, wire_id: str) -> None:
        snapshot = self._snapshot
        if wire_id in snapshot.ids:
            await asyncio.to_thread(self._catalog, snapshot)

    async def close(self) -> None:
        if self._client is not None:
            client, self._client = self._client, None
            await client.close()


class _SparkAgentModel(OpenAIChatCompletionsModel):
    """The SDK creates one adapter per run. Keep the same model across tool turns."""
    def __init__(self, provider, selection, native_options):
        super().__init__(selection, provider.async_client())
        self.provider = provider
        self.selection = selection
        self.native_options = native_options
        self._bound = None

    async def _fetch_response(self, system_instructions, input, model_settings, tools=(), output_schema=None, handoffs=(), *args, **kwargs):
        current = await self.provider._current()
        wire_id = self._bound or current.resolve(self.selection)
        has_image = isinstance(input, list) and any(
            isinstance(item, dict) and isinstance(item.get("content"), list)
            and any(isinstance(part, dict) and part.get("type") == "input_image" for part in item["content"])
            for item in input
        )

        if has_image and any(
            isinstance(part, dict) and any(token in str(part.get("text", "")) for token in ("<|", "|>"))
            for item in input if isinstance(item, dict) and isinstance(item.get("content"), list)
            for part in item["content"]
        ):
            raise ValueError("reserved_local_media_text")

        async def fetch(model):
            settings = model_settings
            instructions = system_instructions
            offered_tools, offered_handoffs = tools, handoffs
            unavailable = False
            if (tools or handoffs) and settings.tool_choice != "none" and not await self.provider._tools_for_model(model):
                if settings.tool_choice not in (None, "auto"):
                    raise SparkSelectionError("tools_unavailable")
                unavailable = True
                offered_tools, offered_handoffs = [], []
                settings = replace(settings, tool_choice=None, parallel_tool_calls=None)
                instructions = ((instructions or "") + "\nTool access is unavailable for this turn. Use only the conversation. "
                                "If the request requires search or any other tool, say it is unavailable. "
                                "Do not claim to have performed actions or looked up information.")
            if has_image:
                options = await self.native_options(spark_model_key(model)) if self.native_options else None
                if options is None:
                    raise ValueError("spark_visual_input_unsupported")
                if options:
                    settings = replace(settings, extra_body={**(settings.extra_body or {}), **options})
            self.model = model
            result = await super(_SparkAgentModel, self)._fetch_response(
                instructions, input, settings, offered_tools, output_schema, offered_handoffs, *args, **kwargs)
            if isinstance(result, tuple):
                initial, stream = result
                return initial, self._checked_stream(stream, model, unavailable)
            if result.model != model:
                raise ValueError("spark_model_mismatch")
            if unavailable and any(choice.message.tool_calls for choice in result.choices):
                raise SparkSelectionError("tools_unavailable")
            return result

        try:
            result = await fetch(wire_id)
        except NotFoundError:
            refreshed = await asyncio.to_thread(self.provider._catalog, current)
            if self._bound is not None:
                raise  # Do not repeat tools or switch an ongoing research conversation.
            replacement = refreshed.resolve(self.selection)
            if replacement == wire_id:
                raise
            wire_id = replacement
            result = await fetch(wire_id)
        self._bound = wire_id
        return result

    @staticmethod
    async def _checked_stream(stream, model, tools_unavailable):
        try:
            async for chunk in stream:
                if chunk.model != model:
                    raise ValueError("spark_model_mismatch")
                if tools_unavailable and any(choice.delta.tool_calls for choice in chunk.choices):
                    raise SparkSelectionError("tools_unavailable")
                yield chunk
        finally:
            await stream.close()
