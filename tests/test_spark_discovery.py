"""Local provider identity and capability boundaries across catalog changes."""
import asyncio
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from agents import ModelSettings
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
import httpx
from openai import NotFoundError

from spark_answer import SparkAnswerProvider, SparkSelectionError


def gone():
    return NotFoundError("missing model", response=httpx.Response(
        404, request=httpx.Request("POST", "http://example.invalid/v1/chat/completions")), body=None)


class SparkDiscoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = SparkAnswerProvider("http://example.invalid/v1", "local")
        self.provider._client = MagicMock()
        self.read = self.enterContext(patch.object(self.provider, "_read_ids"))

    async def test_sticky_singleton_multi_choice_case_and_removed_pins(self):
        self.read.side_effect = [("Alpha",), ("Alpha", "beta"), ("beta", "Gamma"), ("Delta",)]
        self.assertEqual("Alpha", await self.provider.resolve())
        await self.provider.refresh_missing("Alpha")
        self.assertEqual("Alpha", await self.provider.resolve())
        self.assertEqual("beta", await self.provider.resolve("spark:beta"))
        with self.assertRaisesRegex(SparkSelectionError, "choose_model"):
            await self.provider.resolve("spark:BETA")
        await self.provider.refresh_missing("Alpha")
        with self.assertRaisesRegex(SparkSelectionError, "choose_model"):
            await self.provider.resolve()
        with self.assertRaisesRegex(SparkSelectionError, "choose_model"):
            await self.provider.resolve("spark:Alpha")
        await self.provider.refresh_missing("beta")
        self.assertEqual("Delta", await self.provider.resolve("spark:Alpha"))
        self.assertEqual("Delta", self.provider.cached_model())

    async def test_model_listing_is_shared_between_sync_and_async_readers(self):
        lock_entered = threading.Event()

        def listing():
            lock_entered.set()
            time.sleep(0.05)
            return ("One",)

        self.read.side_effect = listing
        first = asyncio.create_task(self.provider.catalog())
        await asyncio.to_thread(lock_entered.wait, 1)
        rows = await asyncio.gather(first, self.provider.catalog(), asyncio.to_thread(self.provider._catalog))
        self.assertEqual([("One",), ("One",), ("One",)], [rows[0], rows[1], rows[2].ids])
        self.read.assert_called_once()

    async def test_listing_failure_never_uses_stale_static_environment_value(self):
        self.read.side_effect = OSError("offline")
        self.assertEqual((), await self.provider.catalog())
        with self.assertRaisesRegex(SparkSelectionError, "unavailable"):
            await self.provider.resolve("spark:Missing")
        self.assertIsNone(self.provider.cached_model())

    async def test_empty_or_partial_catalog_is_not_guessed(self):
        provider = SparkAnswerProvider("http://example.invalid/v1", "local")
        client = MagicMock()
        page = client.__enter__.return_value.models.list.return_value
        page.data = [SimpleNamespace(id="valid"), SimpleNamespace(id="")]
        page.has_more = False
        with patch.object(provider, "_sync_client", return_value=client):
            self.assertEqual((), await provider.catalog())

    async def test_plain_refreshes_once_and_checks_wire_identity(self):
        self.read.side_effect = [("Old",), ("New",)]
        with patch.object(self.provider, "_sync_client") as client:
            create = client.return_value.__enter__.return_value.chat.completions.create
            create.side_effect = [gone(), SimpleNamespace(model="New"), SimpleNamespace(model="Other")]
            result = await asyncio.to_thread(self.provider.plain_completion, "sample", 20)
            self.assertEqual("New", result.model)
            self.assertEqual(["Old", "New"], [call.kwargs["model"] for call in create.call_args_list])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                await asyncio.to_thread(self.provider.plain_completion, "sample", 20)

    async def test_agent_refreshes_before_first_output_and_keeps_ongoing_turns_on_one_id(self):
        self.read.side_effect = [("Old",), ("New",), ("Later",)]
        models = []
        async def fetch(model, *args, **kwargs):
            models.append(model.model)
            if len(models) in (1, 3):
                raise gone()
            return SimpleNamespace(model=model.model)

        adapter = self.provider.agents_model()
        with patch.object(OpenAIChatCompletionsModel, "_fetch_response", fetch):
            await adapter._fetch_response("", "sample", ModelSettings())
            with self.assertRaises(NotFoundError):
                await adapter._fetch_response("", "tool result", ModelSettings())
        self.assertEqual(["Old", "New", "New"], models)
        self.assertEqual("Later", await self.provider.resolve())

    async def test_new_vendor_tools_must_prove_arguments_and_cache_tracks_catalog_changes(self):
        self.read.side_effect = [("Old",), ("New",)]
        create = AsyncMock()
        self.provider._client.chat.completions.create = create
        def completion(**kwargs):
            nonce = kwargs["messages"][0]["content"].split()[-1].rstrip(".")
            fn = SimpleNamespace(name="check_value", arguments='{"value":"' + nonce + '"}')
            calls = [SimpleNamespace(type="function", function=fn)] if kwargs["model"] == "Old" else []
            choice = SimpleNamespace(finish_reason="tool_calls" if calls else "stop",
                                     message=SimpleNamespace(tool_calls=calls))
            return SimpleNamespace(model=kwargs["model"], choices=[choice])
        create.side_effect = completion
        self.assertEqual([True, True], await asyncio.gather(self.provider.tools_available(), self.provider.tools_available()))
        self.assertTrue(self.provider.cached_tools_available())
        await self.provider.refresh_missing("Old")
        self.assertIsNone(self.provider.cached_tools_available())
        self.assertFalse(await self.provider.tools_available())
        self.assertFalse(self.provider.cached_tools_available())
        self.assertEqual(["Old", "New"], [c.kwargs["model"] for c in create.await_args_list])

    async def test_unsupported_tools_preserve_conversation_and_reject_forced_or_fabricated_action(self):
        self.read.return_value = ("TextOnly",)
        result = SimpleNamespace(model="TextOnly", choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[]))])
        with patch.object(self.provider, "_tool_probe", new=AsyncMock(return_value=False)) as probe, \
             patch.object(OpenAIChatCompletionsModel, "_fetch_response", new_callable=AsyncMock) as fetch:
            fetch.return_value = result
            adapter = self.provider.agents_model()
            await adapter._fetch_response("rules", "hello", ModelSettings(), ["tool"])
            args = fetch.await_args.args
            self.assertIn("Tool access is unavailable", args[0])
            self.assertEqual([], args[3])
            with self.assertRaisesRegex(SparkSelectionError, "tools_unavailable"):
                await adapter._fetch_response("rules", "must roll", ModelSettings(tool_choice="roll"), ["tool"])
            fetch.assert_awaited_once()
            result.choices[0].message.tool_calls = ["fabricated"]
            with self.assertRaisesRegex(SparkSelectionError, "tools_unavailable"):
                await adapter._fetch_response("rules", "hello", ModelSettings(), ["tool"])
            probe.assert_awaited_once_with("TextOnly")

    async def test_explicit_tool_probe_refreshes_disappeared_id(self):
        self.read.side_effect = [("Old",), ("New",)]
        with patch.object(self.provider, "_tool_probe", new=AsyncMock(side_effect=[gone(), True])) as probe:
            self.assertTrue(await self.provider.tools_available())
        self.assertEqual(["Old", "New"], [c.args[0] for c in probe.await_args_list])

    async def test_stream_rejects_fabricated_tool_and_closes_original_http_stream(self):
        self.read.return_value = ("TextOnly",)
        class Stream:
            close = AsyncMock()

            async def __aiter__(self):
                yield SimpleNamespace(model="TextOnly", choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=["bad"]))])
        stream = Stream()
        with patch.object(self.provider, "_tool_probe", new=AsyncMock(return_value=False)), \
             patch.object(OpenAIChatCompletionsModel, "_fetch_response", new=AsyncMock(return_value=(None, stream))):
            adapter = self.provider.agents_model()
            _, guarded = await adapter._fetch_response("rules", "hi", ModelSettings(), ["tool"], stream=True)
            with self.assertRaisesRegex(SparkSelectionError, "tools_unavailable"):
                await anext(guarded)
            stream.close.assert_awaited_once()

    async def test_sdk_image_requires_native_qualification_for_exact_wire_model(self):
        self.read.return_value = ("Vendor/One",)
        options = AsyncMock(side_effect=[None, {"reasoning_effort": "none"}])
        adapter = self.provider.agents_model(native_options=options)
        image = [{"role": "user", "content": [{"type": "input_image", "image_url": "synthetic"}]}]
        with patch.object(OpenAIChatCompletionsModel, "_fetch_response", new_callable=AsyncMock) as fetch:
            injected = [{"role": "user", "content": [*image[0]["content"], {"type": "input_text", "text": "<|image_pad|>"}]}]
            with self.assertRaisesRegex(ValueError, "reserved_local_media_text"):
                await adapter._fetch_response("", injected, ModelSettings())
            with self.assertRaisesRegex(ValueError, "visual_input_unsupported"):
                await adapter._fetch_response("", image, ModelSettings())
            fetch.assert_not_awaited()
            fetch.return_value = SimpleNamespace(model="Vendor/One")
            await adapter._fetch_response("", image, ModelSettings())
            self.assertEqual({"reasoning_effort": "none"}, fetch.await_args.args[2].extra_body)
        self.assertEqual(["spark:Vendor/One"] * 2, [call.args[0] for call in options.await_args_list])
