"""Admission, model selection and bounded delivery for explicitly linked clips."""
import asyncio
import io
import json
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from tests.support import configure_test_environment, FakeMessage

configure_test_environment()
import main
from chat_model_settings import ChatModelSettingsStore, SPARK_MODEL, media_model_allowed
from media_frames import FfmpegMediaFrameAdapter, MediaFrameCandidate, MediaFrameLimits, MediaFrameResult


LINK = "https://www.tiktok.com/@sample/video/7000000000000000001"
PAGE = "https://example.org/post/42"
FILE = "https://example.org/short.MP4?sample=1"


class TikTokRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.store = ChatModelSettingsStore(Path(tmp) / "settings.sqlite3")
        self.enterContext(patch.object(main, "CHAT_MODEL_SETTINGS", self.store))
        self.enterContext(patch.object(main, "CONFIG", replace(main.CONFIG, tiktok_video_enabled=True, public_video_url_enabled=True,
            media_frame_extraction_enabled=True, telegram_turn_assembly_enabled=False, chat_inflight_guard_enabled=False)))
        self.enterContext(patch.object(main, "video_jobs", set()))
        self.enterContext(patch.object(main, "telegram_turn_tasks", set()))
        self.context = SimpleNamespace(bot=SimpleNamespace(id=999, username="aigan"))
        self.message = FakeMessage("What happens in this clip? " + LINK, chat_type="private")
        self.normal = self.enterContext(patch.object(main, "run_admitted_prompt", new_callable=AsyncMock))
        self.delivery = self.enterContext(patch.object(main, "send_reply", new_callable=AsyncMock))
        self.delivery.return_value = SimpleNamespace(delivered_chunks=())
        self.presence = SimpleNamespace(start=AsyncMock(), stop=AsyncMock())
        self.enterContext(patch.object(main, "activity_presence_for_message", return_value=self.presence))
        self.client = MagicMock()
        self.client.__aenter__.return_value = self.client
        self.client.responses.create = AsyncMock()
        self.enterContext(patch.object(main, "AsyncOpenAI", return_value=self.client))

    def model_outputs(self, *texts):
        self.client.responses.create.side_effect = [SimpleNamespace(output_text=text, status="completed") for text in texts]

    def select(self, key, model, revision=0):
        self.store.set_media_model(self.message.chat_id, key, model, expected_revision=revision,
                                   role="admin", available=(model,))

    async def dispatch(self):
        await main.handle_prompt(self.message, self.context, self.message.text, allow_pending_wait=False)

    def test_one_explicit_source_from_authored_request_or_direct_same_chat_reply(self):
        self.assertEqual(main.requested_video_link(self.message, self.message.text), ("tiktok", LINK))
        for prompt in (LINK, LINK + "?!", "Describe https://youtu.be/x", "What about " + LINK + " https://example.com"):
            self.assertIsNone(main.requested_video_link(self.message, prompt))
        self.message.reply_to_message = FakeMessage(LINK)
        self.assertEqual(main.requested_video_link(self.message, "What happens?"), ("tiktok", LINK))
        self.assertEqual(main.requested_video_link(self.message, "Read https://example.com"), ("public_video", "https://example.com"))
        self.message.reply_to_message.chat_id = -2
        self.assertIsNone(main.requested_video_link(self.message, "What happens?"))
        self.assertTrue(media_model_allowed("tiktok", SPARK_MODEL))
        self.assertEqual(main.video_answer_settings(-2, "tiktok"), ("gpt-6.1-terra", "none"))
        with patch.object(self.store, "media_selection", return_value=(SPARK_MODEL, 1)):
            self.assertEqual(main.video_answer_settings(-2, "tiktok"), (SPARK_MODEL, "auto"))
        with patch.object(self.store, "media_selection", return_value=("unknown-model", 1)):
            with self.assertRaises(main.ChatModelSettingsUnavailable):
                main.video_answer_settings(-2, "tiktok")

    def test_public_candidate_selects_one_link_before_semantic_inspection(self):
        for prompt, expected in (
                ("Опиши кадри " + PAGE, PAGE), ("What is shown? " + FILE, FILE),
                ("Summarize the article " + PAGE, PAGE), ("Video games are fun " + PAGE, PAGE),
                ("Глянь відео " + PAGE + " " + FILE, None), ("@bot " + FILE, None),
                ("Глянь відео " + " ".join((FILE, FILE, FILE, PAGE)), None),
                ("Describe this video https://youtu.be/sample", None),
                ("Describe this video https://www.instagram.com/reel/sample", "https://www.instagram.com/reel/sample")):
            with self.subTest(prompt=prompt):
                value = main.requested_video_link(self.message, prompt)
                self.assertEqual(value, ("public_video", expected) if expected else None)
        self.message.reply_to_message = FakeMessage("Ось коротке відео " + PAGE)
        self.assertEqual(main.requested_video_link(self.message, "Що тут відбувається?"), ("public_video", PAGE))
        for ask in ("Перекажи", "Резюмуй", "Транскрибуй", "Зроби конспект", "Зроби стислий виклад"):
            with self.subTest(ask=ask):
                self.assertEqual(main.requested_video_link(self.message, ask), ("public_video", PAGE))
                self.assertEqual(main.requested_video_link(self.message, ask + " відео " + PAGE), ("public_video", PAGE))
        self.assertEqual(main.requested_video_link(self.message, "Summarize the article"), ("public_video", PAGE))
        self.message.reply_to_message = FakeMessage("Previous article " + PAGE)
        self.assertEqual(main.requested_video_link(self.message, "Що думаєш?"), ("public_video", PAGE))
        self.message.reply_to_message.entities = [SimpleNamespace(type=main.MessageEntity.TEXT_LINK, url=FILE)]
        self.assertIsNone(main.requested_video_link(self.message, "Опиши відео"))
        self.message.reply_to_message.text = "Плеєр"
        self.assertEqual(main.requested_video_link(self.message, "Опиши відео"), ("public_video", FILE))
        self.message.reply_to_message.text = FILE
        self.assertEqual(main.requested_video_link(self.message, "Опиши відео"), ("public_video", FILE))
        self.message.reply_to_message.chat_id = 2
        self.assertIsNone(main.requested_video_link(self.message, "Опиши відео"))
        with patch.object(main, "CONFIG", replace(main.CONFIG, tiktok_video_enabled=False)):
            self.assertIsNone(main.requested_video_link(self.message, "Describe the video " + LINK))
        self.message.forward_from = SimpleNamespace(id=234)
        self.assertIsNone(main.requested_video_link(self.message, "Describe the video " + FILE))

    async def test_passive_group_link_is_silent_and_article_uses_ordinary_route(self):
        with patch.object(main, "remember_message_persistently", new_callable=AsyncMock), \
             patch.object(main, "fetch_public_video", new_callable=AsyncMock) as fetch:
            passive = FakeMessage("Describe the video " + FILE, chat_type="supergroup")
            await main.text_message(SimpleNamespace(effective_message=passive), self.context)
            self.assertFalse(passive.reply_calls)
            self.normal.assert_not_awaited()
            self.client.responses.create.assert_not_awaited()
            self.model_outputs('{"visual_evidence":"","speech_evidence":""}')
            self.message.text = "Summarize this article " + PAGE
            await main.text_message(SimpleNamespace(effective_message=self.message), self.context)
            await asyncio.gather(*main.telegram_turn_tasks)
            self.normal.assert_awaited_once()
            self.client.responses.create.assert_awaited_once()
            fetch.assert_not_awaited()

    async def test_article_stays_available_when_generic_media_is_disabled_or_busy(self):
        self.message.text = "Explain the author's argument " + PAGE
        chat = self.message.chat_id
        self.store.tools.set_enabled(chat, "public_video", False, expected_revision=self.store.tools.resolve(chat).revision)
        with patch.object(main, "fetch_public_video", new_callable=AsyncMock) as fetch:
            await self.dispatch()
            self.normal.assert_awaited_once()
            self.store.tools.set_enabled(chat, "public_video", True, expected_revision=self.store.tools.resolve(chat).revision)
            with patch.object(main, "video_jobs", {(i, i) for i in range(3)}):
                await self.dispatch()
            self.assertEqual(self.normal.await_count, 2)
            self.client.responses.create.assert_not_awaited()
            fetch.assert_not_awaited()

    async def test_semantic_public_request_checks_current_evidence_before_fetch(self):
        self.select("public_video", SPARK_MODEL)
        self.message.reply_to_message = FakeMessage(PAGE, chat_type="private")
        self.message.text = "Rely on what your eyes and ears reveal."
        async def local(instructions, question, *, schema, before_call, selection):
            self.assertEqual(selection, SPARK_MODEL)
            self.assertEqual(schema, main.linked_video_intent.REQUEST_FORMAT)
            self.assertEqual(instructions, main.linked_video_intent.PUBLIC_REQUEST)
            before_call()
            return SimpleNamespace(model="local", usage=None, choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps({"visual_evidence": "your eyes", "speech_evidence": quote})))])
        async def inspect(path, **options):
            self.assertEqual(options["mode"], "both")
            self.assertNotIn("speech_scope", options)
            return "Combined evidence."
        with patch.object(main.SPARK_MEDIA_VISION, "clip_response", side_effect=local), \
             patch.object(main, "fetch_public_video", new_callable=AsyncMock) as fetch, \
             patch.object(main, "inspect_local_clip", side_effect=inspect):
            quote = "not in the current question"
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            self.normal.assert_awaited_once()
            fetch.assert_not_awaited()
            quote = "your eyes and ears"
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            fetch.assert_awaited_once()
            self.assertEqual(self.delivery.await_args.args[1], "Combined evidence.")
            self.client.responses.create.assert_not_awaited()

    async def test_youtube_independent_read_uses_selected_model_and_no_caption_workflow(self):
        self.select("video", SPARK_MODEL)
        self.message.text = "Watch and listen for yourself, then explain their decision."
        self.message.reply_to_message = FakeMessage("https://youtu.be/A1b2C3d4E5F", chat_type="private")
        self.enterContext(patch.dict(os.environ, {"AIGAN_MEDIA_LIBRARY": "/app/media-library", "YOUTUBE_AUDIO_FALLBACK": "true"}))
        content = [{"type": "input_text", "text": "synthetic observations"}]
        async def local(instructions, model_input, *, schema, before_call, selection, max_tokens=None):
            self.assertEqual(selection, SPARK_MODEL)
            self.assertEqual(max_tokens, None if schema else 1500)
            before_call()
            if schema:
                self.assertEqual(schema, main.linked_video_intent.REQUEST_FORMAT)
                self.assertEqual(instructions, main.linked_video_intent.YOUTUBE_REQUEST)
                text = json.dumps({"visual_evidence": "Watch", "speech_evidence": "listen for yourself"})
            else:
                self.assertEqual(instructions, main.linked_video_intent.OVERVIEW_ANSWER)
                self.assertEqual(model_input[0]["content"], content)
                text = "They picked the blue door."
            return SimpleNamespace(model="local", usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
        with patch.object(main.SPARK_MEDIA_VISION, "clip_response", side_effect=local), \
             patch.object(main, "youtube_overview_content", new_callable=AsyncMock, return_value=content) as overview, \
             patch.object(main, "deliver_youtube_media", new_callable=AsyncMock) as captions:
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            self.assertEqual(overview.await_args.args[0], "A1b2C3d4E5F")
            self.assertTrue(overview.await_args.kwargs["speech"] and overview.await_args.kwargs["visual"])
            self.assertEqual(self.delivery.await_args.args[1], "They picked the blue door.")
            self.client.responses.create.assert_not_awaited()
            captions.assert_not_awaited()
            self.normal.assert_not_awaited()

    async def test_public_youtube_embed_reuses_verdict_and_checks_both_owners(self):
        self.enterContext(patch.dict(os.environ, {"AIGAN_MEDIA_LIBRARY": "/app/media-library", "YOUTUBE_AUDIO_FALLBACK": "true"}))
        self.message.text = "Explain what you see and hear " + PAGE
        chat = self.message.chat_id
        def toggle(tool, enabled):
            self.store.tools.set_enabled(chat, tool, enabled, expected_revision=self.store.tools.resolve(chat).revision)
        async def overview(video_id, **opts):
            self.assertEqual(video_id, "A1b2C3d4E5F")
            self.assertTrue(opts["visual"] and opts["speech"])
            self.assertFalse(main.video_jobs)
            self.assertEqual(len(main.youtube_media_jobs), 1)
            opts["check_speech"]()
            if revoke:
                toggle("public_video", False)
                toggle("public_video", True)
            return [{"type": "input_text", "text": "sampled evidence"}]
        with patch.object(main, "fetch_public_video", side_effect=main.EmbeddedYouTubeVideo("A1b2C3d4E5F")), \
             patch.object(main, "youtube_overview_content", side_effect=overview) as prepare:
            decision = '{"visual_evidence":"what you see","speech_evidence":"hear"}'
            for disabled, revoke in ((True, False), (False, True), (False, False)):
                with self.subTest(disabled=disabled, revoke=revoke):
                    toggle("youtube", not disabled)
                    self.model_outputs(decision, "Both sources confirm the choice.")
                    self.client.responses.create.reset_mock()
                    self.delivery.reset_mock()
                    prepare.reset_mock()
                    await self.dispatch()
                    await asyncio.gather(*main.telegram_turn_tasks)
                    self.assertFalse(main.youtube_media_jobs or main.video_jobs)
                    self.assertEqual(prepare.await_count, int(not disabled))
                    self.assertEqual(self.client.responses.create.await_count, 1 if disabled or revoke else 2)
                    if disabled or revoke:
                        self.delivery.assert_not_awaited()
                        self.assertTrue(self.message.reply_calls)
                    else:
                        self.assertEqual(self.delivery.await_args.args[1], "Both sources confirm the choice.")
            self.normal.assert_not_awaited()

    async def test_page_intent_outage_does_not_break_articles_or_guess_about_known_files(self):
        self.client.responses.create.side_effect = TimeoutError()
        with patch.object(main, "fetch_public_video", new_callable=AsyncMock) as fetch:
            self.message.text = "Who wrote this? " + PAGE
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            self.normal.assert_awaited_once()
            self.delivery.assert_not_awaited()
            self.message.text = "Watch carefully " + FILE
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            self.assertEqual(self.normal.await_count, 1)
            self.assertIn("Не вдалося", self.delivery.await_args.args[1])
            fetch.assert_not_awaited()

    async def test_youtube_intent_outage_preserves_caption_read_and_document_paths(self):
        self.enterContext(patch.dict(os.environ, {"AIGAN_MEDIA_LIBRARY": "/app/media-library", "YOUTUBE_AUDIO_FALLBACK": "true"}))
        self.message.reply_to_message = FakeMessage("https://youtu.be/A1b2C3d4E5F", chat_type="private")
        async def read(*args):
            self.assertTrue(main.YOUTUBE_CAPTION_READ_ONLY.get())
        self.normal.side_effect = read
        async def model(**kwargs):
            if kwargs["instructions"] == main.SOURCE_INSTRUCTIONS:
                return SimpleNamespace(output_text=json.dumps({"source": "native_first", "evidence": "complete transcript"}), status="completed")
            raise TimeoutError()
        self.client.responses.create.side_effect = model
        with patch.object(main, "youtube_overview_content", new_callable=AsyncMock) as overview, \
             patch.object(main, "deliver_youtube_media", new_callable=AsyncMock) as doc:
            self.message.text = "Who runs this channel?"
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            self.normal.assert_awaited_once()
            self.assertFalse(main.YOUTUBE_CAPTION_READ_ONLY.get())
            doc.assert_not_awaited()
            self.message.text = "Provide the complete transcript."
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            doc.assert_awaited_once()
            self.assertEqual(doc.await_args.kwargs["source"], "native_first")
            overview.assert_not_awaited()
            self.assertEqual(self.normal.await_count, 1)

    async def test_youtube_cancel_stops_typing_and_releases_capacity(self):
        self.enterContext(patch.dict(os.environ, {"AIGAN_MEDIA_LIBRARY": "/app/media-library", "YOUTUBE_AUDIO_FALLBACK": "true"}))
        self.message.text = "Look and listen " + "https://youtu.be/A1b2C3d4E5F"
        self.model_outputs('{"visual_evidence":"Look","speech_evidence":"listen"}')
        started = asyncio.Event()
        async def wait(*args, **kwargs):
            started.set()
            await asyncio.Future()
        with patch.object(main, "youtube_overview_content", side_effect=wait):
            await self.dispatch()
            await asyncio.wait_for(started.wait(), 2)
            task, = main.telegram_turn_tasks
            self.presence.start.assert_awaited_once()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.presence.stop.assert_awaited_once()
            self.assertFalse(main.youtube_media_jobs)
            self.delivery.assert_not_awaited()

    async def test_rollout_off_restores_text_route_without_acquisition_or_media_model_calls(self):
        with patch.dict(os.environ):
            os.environ.pop("PUBLIC_VIDEO_URL_ENABLED", None)
            self.assertFalse(main.Config.from_env().public_video_url_enabled)
            os.environ["PUBLIC_VIDEO_URL_ENABLED"] = "true"
            self.assertTrue(main.Config.from_env().public_video_url_enabled)
        with patch.object(main, "CONFIG", replace(main.CONFIG, public_video_url_enabled=False)), \
             patch.object(main, "normalize_public_video_url") as normalize, \
             patch.object(main, "fetch_public_video", new_callable=AsyncMock) as fetch:
            self.assertFalse(main.CHAT_MODEL_UI.tool_available("public_video"))
            self.assertEqual(main.requested_video_link(self.message, self.message.text), ("tiktok", LINK))
            self.message.text = "Перекажи відео " + FILE
            await self.dispatch()
            self.normal.assert_awaited_once()
            normalize.assert_not_called()
            fetch.assert_not_awaited()
            self.client.responses.create.assert_not_awaited()
            self.assertFalse(main.video_jobs)
        self.assertTrue(main.CHAT_MODEL_UI.tool_available("public_video"))

    async def test_public_404_does_not_generate_an_answer_and_the_text_lane_remains_free(self):
        self.message.reply_to_message = FakeMessage(FILE)
        self.message.text = "Опиши ключові моменти відео і логотип у кадрі"
        self.model_outputs('{"visual_evidence":"логотип у кадрі","speech_evidence":""}')
        started, finish = asyncio.Event(), asyncio.Event()
        async def fetch(url, destination, *, max_bytes, max_duration, before_call):
            self.assertEqual(url, FILE)
            before_call()
            started.set()
            await finish.wait()
            raise main.PublicVideoUnavailable("not_found")
        with patch.object(main, "fetch_public_video", side_effect=fetch), patch.object(main, "system_event") as event:
            await self.dispatch()
            try:
                await asyncio.wait_for(started.wait(), 2)
                self.assertEqual(1, len(main.video_jobs))
                text = FakeMessage("How's it going?", chat_type="private", message_id=103)
                await main.handle_prompt(text, self.context, text.text, allow_pending_wait=False)
                self.normal.assert_awaited_once()
            finally:
                finish.set()
                await asyncio.gather(*main.telegram_turn_tasks)
        self.client.responses.create.assert_awaited_once()
        self.assertEqual(self.client.responses.create.await_args.kwargs["model"], "gpt-6.1-terra")
        self.assertNotIn(FILE, str(self.client.responses.create.await_args))
        self.assertIn("404", self.delivery.await_args.args[1])
        failure = next(c.kwargs for c in event.call_args_list if c.kwargs.get("event_type") == "acquisition_failed")
        self.assertEqual(set(failure), {"component", "event_type", "route", "message", "duration_ms"})
        self.assertEqual(failure["message"], "not_found")
        self.assertGreaterEqual(failure["duration_ms"], 0)
        self.assertNotIn(FILE, str(failure))
        self.assertEqual(str(main.PublicVideoUnavailable(FILE)), "unavailable")
        self.assertEqual("public_video", self.delivery.await_args.kwargs["route"])
        self.normal.assert_awaited_once()
        self.assertFalse(main.video_jobs)

    async def test_public_video_needs_both_permissions_and_rechecks_before_delivery(self):
        self.message.text = "Опиши відео " + FILE
        def set_tool(key, enabled):
            chat = self.message.chat_id
            self.store.tools.set_enabled(chat, key, enabled, expected_revision=self.store.tools.resolve(chat).revision)
        with patch.object(main, "fetch_public_video", new_callable=AsyncMock) as fetch:
            for key in ("web", "public_video"):
                set_tool(key, False)
                await self.dispatch()
                await asyncio.gather(*main.telegram_turn_tasks)
                fetch.assert_not_awaited()
                self.client.responses.create.assert_not_awaited()
                self.assertIn("вимкнено", self.delivery.await_args.args[1])
                self.normal.assert_not_awaited()
                set_tool(key, True)
            self.model_outputs('{"visual_evidence":"Опиши відео","speech_evidence":""}')
            async def inspect(_source, **options):
                self.assertEqual("public_video_clip", options["source_family"])
                set_tool("web", False)
                set_tool("web", True)
                return "protected visual details"
            with patch.object(main, "inspect_local_clip", side_effect=inspect):
                await self.dispatch()
                await asyncio.gather(*main.telegram_turn_tasks)
            fetch.assert_awaited_once()
            self.assertIn("вимкнено", self.delivery.await_args.args[1])
            self.assertNotIn("protected", self.delivery.await_args.args[1])

    async def test_revoke_during_unrelated_decision_never_falls_through_to_web(self):
        self.message.text = "Резюмуй відео " + PAGE
        def decide(**kwargs):
            chat = self.message.chat_id
            revision = self.store.tools.resolve(chat).revision
            self.store.tools.set_enabled(chat, "public_video", False, expected_revision=revision)
            return SimpleNamespace(output_text='{"visual_evidence":"","speech_evidence":""}', status="completed")
        self.client.responses.create.side_effect = decide
        with patch.object(main, "fetch_public_video", new_callable=AsyncMock) as fetch:
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            self.normal.assert_not_awaited()
            fetch.assert_not_awaited()
            self.assertIn("вимкнено", self.delivery.await_args.args[1])

    async def test_malformed_local_intent_stops_without_falling_back_or_downloading(self):
        self.select("tiktok", SPARK_MODEL)
        for number, text in enumerate(("{}", '{"inspect":"unknown"}', '{"inspect":"unrelated"}')):
            self.message = FakeMessage("Inspect this clip " + LINK, chat_type="private", message_id=200+number)
            result = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                                     usage=None, model="local")
            with patch.object(main.SPARK_MEDIA_VISION, "clip_response", new=AsyncMock(return_value=result)), \
                    patch.object(main, "fetch_tiktok_video", new_callable=AsyncMock) as fetch:
                await self.dispatch()
                await asyncio.gather(*main.telegram_turn_tasks)
                fetch.assert_not_awaited()
                self.client.responses.create.assert_not_awaited()
            if number < 2:
                self.normal.assert_not_awaited()
                self.assertIn("Не вдалося", self.delivery.await_args.args[1])
            else:
                self.normal.assert_awaited_once()

    async def test_local_stt_checks_request_scope_and_current_permission(self):
        self.select("tiktok", SPARK_MODEL)
        public_file = Path(self.enterContext(tempfile.TemporaryDirectory())) / "frame.jpg"
        public_file.write_bytes(b"frame")

        @asynccontextmanager
        async def frame_session(request):
            yield MediaFrameResult(True, frames=(MediaFrameCandidate(public_file, 0, 0),), metadata={"has_audio": True})

        async def fetch(url, destination, **kwargs):
            destination.write_bytes(b"video")

        cloud_stt = AsyncMock(return_value=SimpleNamespace(text="The spoken line.", usage=None))
        self.client.audio.transcriptions.create = cloud_stt
        cases = [
            ("Describe the visible change in English.", "both", "visual", "", False),
            ("Переклади напис на екрані.", "speech", "visual", "", False),
            ("Is there instrumental music?", "both", "other_audio", "", False),
            ("What color is the sign?", "speech", "spoken_words", "transcribe", False),
            ("Переклади слова диктора.", "speech", "spoken_words", "слова диктора", True),
            ("Describe the scene and translate the dialogue.", "both", "spoken_words", "translate the dialogue", True),
            ("У чому суть ролика?", "both", "spoken_words", "суть ролика", True),
            ("What is the point of this clip?", "frames", "spoken_words", "the point of this clip", True),
            ("Summarize just the visuals.", "frames", "visual", "", False),
            ("Describe the last frame.", "frames", "spoken_words", "summarize the dialogue", False),
            ("Transcribe the clip.", "speech", "spoken_words", "Transcribe", False),
        ]
        for i, (request, decision, source, quote, expected_cloud) in enumerate(cases):
            with self.subTest(request=request):
                cloud_stt.reset_mock()
                self.delivery.reset_mock()
                self.message = FakeMessage(request + " " + LINK, chat_type="private", message_id=400+i)
                async def local(instructions, model_input, *, schema, before_call, selection):
                    self.assertEqual(selection, main.SPARK_MODEL)
                    before_call()
                    if schema == main.VIDEO_INTENT_FORMAT["format"]:
                        self.assertEqual(instructions, main.TIKTOK_INTENT_INSTRUCTIONS)
                        answer = json.dumps({"inspect": decision})
                    elif schema == main.SPEECH_SCOPE_FORMAT:
                        self.assertEqual(instructions, main.TIKTOK_SPEECH_SCOPE_INSTRUCTIONS)
                        answer = json.dumps({"source": source, "evidence": quote})
                    else:
                        content = model_input[0]["content"]
                        has_images = any(part["type"] == "input_image" for part in content)
                        expected_instructions = (main.TIKTOK_ANSWER_INSTRUCTIONS if expected_cloud and has_images
                                                 else main.VIDEO_ANSWER_INSTRUCTIONS)
                        self.assertEqual(instructions, expected_instructions)
                        if expected_cloud:
                            self.assertEqual(has_images, decision != "speech")
                            self.assertEqual(json.loads(content[0]["text"])["speech_evidence"], "The spoken line.")
                        else:
                            self.assertTrue(has_images)
                        answer = "Answer from the available evidence."
                    return SimpleNamespace(model="local", usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])
                async def extract(source_path, ffmpeg, duration, transcribe):
                    if i == len(cases)-1:
                        policy = self.store.tools.resolve(self.message.chat_id)
                        self.store.tools.set_enabled(self.message.chat_id, "tiktok", False, expected_revision=policy.revision)
                    return await transcribe(io.BytesIO(b"audio"))
                with patch.object(main.SPARK_MEDIA_VISION, "clip_response", side_effect=local), \
                     patch.object(main, "fetch_tiktok_video", side_effect=fetch), \
                     patch.object(main, "runtime_media_frame_adapter", return_value=SimpleNamespace(frame_session=frame_session)), \
                     patch("telegram_video.transcribe_clip", side_effect=extract) as extraction:
                    await self.dispatch()
                    await asyncio.gather(*main.telegram_turn_tasks)
                self.assertEqual(int(expected_cloud), cloud_stt.await_count)
                if not expected_cloud and i != len(cases)-1:
                    extraction.assert_not_awaited()
                delivered = self.delivery.await_args.args[1]
                if source == "other_audio":
                    self.assertIn("музику", delivered)
                elif i == len(cases)-1:
                    self.assertIn("недоступний", delivered)
                elif i != 3:
                    self.assertIn("Answer from the available evidence.", delivered)
                self.client.responses.create.assert_not_awaited()

    async def test_tiktok_reply_about_the_topic_includes_speech_and_frames(self):
        self.message.reply_to_message = FakeMessage(LINK, chat_type="private")
        self.message.text = "What is the main point?"
        self.model_outputs('{"inspect":"both"}', "A speaker explains the results.")
        self.client.audio.transcriptions.create = AsyncMock(return_value=SimpleNamespace(text="Results."))

        async def fetch(url, destination, **limits):
            destination.write_bytes(b"clip")

        @asynccontextmanager
        async def frame_session(request):
            frame = request.source_path.with_suffix(".jpg")
            frame.write_bytes(b"frame")
            yield MediaFrameResult(True, frames=(MediaFrameCandidate(frame, 0, 0),), metadata={"has_audio": True})

        async def extract(source, ffmpeg, duration, transcribe):
            return await transcribe(io.BytesIO(b"audio"))

        with patch.object(main, "runtime_media_frame_adapter", return_value=SimpleNamespace(frame_session=frame_session)), \
             patch.object(main, "fetch_tiktok_video", side_effect=fetch), \
             patch("telegram_video.transcribe_clip", side_effect=extract):
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
        route, answer = self.client.responses.create.await_args_list
        self.assertEqual(route.kwargs["instructions"], main.TIKTOK_INTENT_INSTRUCTIONS)
        self.client.audio.transcriptions.create.assert_awaited_once()
        content = answer.kwargs["input"][0]["content"]
        self.assertEqual(json.loads(content[0]["text"])["speech_evidence"], "Results.")
        self.assertTrue(any(part["type"] == "input_image" for part in content))
        self.assertEqual(self.delivery.await_args.args[1], "A speaker explains the results.")

    async def test_passive_group_and_private_bare_link_do_not_start_tiktok(self):
        self.model_outputs()
        with patch.object(main, "remember_message_persistently", new_callable=AsyncMock), \
             patch.object(main, "fetch_tiktok_video", new_callable=AsyncMock) as fetch:
            passive = FakeMessage(self.message.text, chat_type="supergroup")
            await main.text_message(SimpleNamespace(effective_message=passive), self.context)
            self.normal.assert_not_awaited()
            self.assertFalse(passive.reply_calls)
            self.message.text = LINK
            await self.dispatch()
            self.normal.assert_awaited_once()
            fetch.assert_not_awaited()
            self.client.responses.create.assert_not_awaited()

    async def test_frozen_tiktok_model_receives_frames_and_ordinary_chat_can_proceed(self):
        self.select("tiktok", "gpt-6-luna")
        self.select("video", "gpt-6.1-sol")
        self.model_outputs('{"inspect":"frames"}', "Test frame received.")
        started, proceed = asyncio.Event(), asyncio.Event()
        paths = []

        async def fetch(url, destination, **limits):
            self.assertEqual(url, LINK)
            self.assertGreater(limits["max_bytes"], 0)
            paths.append(destination)
            started.set()
            await proceed.wait()
            destination.write_bytes(b"synthetic clip")

        @asynccontextmanager
        async def frame_session(request):
            self.assertEqual(request.source_family, "tiktok_clip")
            self.assertEqual(request.source_path.read_bytes(), b"synthetic clip")
            frame = request.source_path.with_suffix(".jpg")
            frame.write_bytes(b"synthetic frame")
            yield MediaFrameResult(True, frames=(MediaFrameCandidate(frame, 0, 0),))

        with patch.object(main, "fetch_tiktok_video", side_effect=fetch), patch.object(
                main, "runtime_media_frame_adapter", return_value=SimpleNamespace(frame_session=frame_session)):
            await self.dispatch()
            try:
                await asyncio.wait_for(started.wait(), 2)
                await self.dispatch()
                ordinary = FakeMessage("How do thermometers work?", chat_type="private", message_id=102)
                await main.handle_prompt(ordinary, self.context, ordinary.text, allow_pending_wait=False)
                self.normal.assert_awaited_once()
                self.select("tiktok", "gpt-6.1-terra", revision=1)
            finally:
                proceed.set()
                await asyncio.gather(*main.telegram_turn_tasks)
        calls = self.client.responses.create.await_args_list
        self.assertEqual(["gpt-6-luna", "gpt-6-luna"], [call.kwargs["model"] for call in calls])
        self.assertNotIn(LINK, str(calls))
        self.assertTrue(any(part["type"] == "input_image" for part in calls[1].kwargs["input"][0]["content"]))
        self.assertEqual(self.delivery.await_args.kwargs["route"], "tiktok_video")
        self.assertEqual(self.delivery.await_args.args[1], "Test frame received.")
        self.assertFalse(paths[0].parent.exists())
        self.assertFalse(main.video_jobs)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
    async def test_actual_duration_uses_tiktok_budget_and_preserves_telegram_budget(self):
        adapter = FfmpegMediaFrameAdapter(limits=MediaFrameLimits(max_duration_seconds=90, candidate_frame_count=4,
            selected_frame_count=2, output_width=64, timeout_seconds=10))
        with tempfile.TemporaryDirectory() as tmp:
            for seconds, accepted in ((108, True), (180, True), (181, False)):
                with self.subTest(seconds=seconds):
                    fixture = Path(tmp) / f"clip-{seconds}.mp4"
                    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        f"color=blue:s=64x48:r=1:d={seconds}", "-c:v", "mpeg4", str(fixture)],
                        check=True, timeout=10)
                    async def fetch(_url, destination, *, max_bytes, max_duration):
                        self.assertEqual((max_bytes, max_duration), (20_000_000, 180))
                        shutil.copyfile(fixture, destination)
                    self.model_outputs('{"inspect":"frames"}', "Two blue samples.")
                    self.client.responses.create.reset_mock()
                    with patch.object(main, "runtime_media_frame_adapter", return_value=adapter), \
                         patch.object(main, "fetch_tiktok_video", side_effect=fetch):
                        await self.dispatch()
                        await asyncio.gather(*main.telegram_turn_tasks)
                    answer = self.delivery.await_args.args[1]
                    self.assertEqual(self.client.responses.create.await_count, 2 if accepted else 1)
                    self.assertIn("Two blue" if accepted else "задовге", answer)
                    if seconds == 108:
                        async def download(custom_path):
                            shutil.copyfile(fixture, custom_path)
                        remote = SimpleNamespace(file_size=fixture.stat().st_size, download_to_drive=download)
                        attachment = SimpleNamespace(file_size=remote.file_size, get_file=AsyncMock(return_value=remote))
                        self.model_outputs('{"inspect":"speech"}')
                        with patch.object(main, "runtime_media_frame_adapter", return_value=adapter):
                            await main.respond_to_video_request(self.message, "Describe this", attachment,
                                                                ("gpt-6.1-terra", "none"))
                        self.assertIn("мовлення", self.delivery.await_args.args[1])
                        self.assertIn("90 с", self.delivery.await_args.args[1])

    async def test_cancelled_download_cleans_work_directory_and_worker_slot(self):
        started = asyncio.Event()
        paths = []
        self.model_outputs('{"inspect":"speech"}')

        async def fetch(_url, destination, **_limits):
            destination.write_bytes(b"partial")
            paths.append(destination)
            started.set()
            await asyncio.Future()

        with patch.object(main, "fetch_tiktok_video", side_effect=fetch):
            await self.dispatch()
            await asyncio.wait_for(started.wait(), 2)
            task, = main.telegram_turn_tasks
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertFalse(paths[0].parent.exists())
        self.assertFalse(main.video_jobs)
        self.delivery.assert_not_awaited()
        self.presence.stop.assert_awaited_once()

    async def test_unrelated_declined_then_inaccessible_clip_gives_upload_alternative(self):
        self.enterContext(patch.object(main, "CONFIG", replace(main.CONFIG,
            media_frame_max_duration_seconds=72, media_frame_max_bytes=5_000_000)))
        self.model_outputs('{"inspect":"unrelated"}', '{"inspect":"both"}')
        with patch.object(main, "fetch_tiktok_video", side_effect=main.TikTokUnavailable("unavailable")) as fetch:
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            fetch.assert_not_awaited()
            self.normal.assert_awaited_once()
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            fetch.assert_awaited_once()
        self.assertIn("відеофайлом", self.delivery.await_args.args[1])
        self.assertIn("до 72 с і 5 МБ на файл", self.delivery.await_args.args[1])
        self.assertIn("два або більше фрагментів", self.delivery.await_args.args[1])
        self.assertEqual(2, self.client.responses.create.await_count)
        self.presence.stop.assert_awaited_once()
        self.assertFalse(main.video_jobs)

    async def test_revoked_at_classification_stops_download_and_further_model_calls(self):
        async def classify(**_kwargs):
            chat = self.message.chat_id
            policy = self.store.tools.resolve(chat)
            self.store.tools.set_enabled(chat, "tiktok", False, expected_revision=policy.revision)
            return SimpleNamespace(status="completed", output_text='{"inspect":"frames"}')

        self.client.responses.create.side_effect = classify
        with patch.object(main, "fetch_tiktok_video", new_callable=AsyncMock) as fetch:
            await self.dispatch()
            await asyncio.gather(*main.telegram_turn_tasks)
            fetch.assert_not_awaited()
        self.assertIn("недоступний", self.delivery.await_args.args[1])
        self.client.responses.create.assert_awaited_once()
