"""Regression checks for independent audio plus representative visual samples."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

import youtube_av_overview as overview
from youtube_media_cache import open_video
from youtube_timestamp_frames import PreviewFrame, YouTubePreviewUnavailable


VIDEO = "A1b2C3d4E5F"


class YoutubeOverviewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / ".aigan-media-cache").touch()
        self.audio = self.root / "fixture.audio"
        self.audio.write_bytes(b"fixture audio")
        self.transcribe = AsyncMock()
        frame = self.root / "fixture.jpg"
        frame.write_bytes(b"fixture frame")
        self.frames = self.enterContext(patch.object(overview, "youtube_frames", new_callable=AsyncMock))
        self.frames.return_value = (PreviewFrame(1500, frame, "YouTube video frame"),)
        self.policy = Mock()

    async def run_job(self, **options):
        return await overview.youtube_overview_content(VIDEO, question="Describe the recording", root=self.root,
            chat_id=101, transcribe=self.transcribe, check_allowed=self.policy.allowed,
            check_speech=self.policy.speech, check_visual=self.policy.visual, **options)

    async def test_complete_captions_are_excluded_and_own_audio_reused(self):
        with open_video(self.root, 101, VIDEO) as cache:
            cache.save_audio(self.audio, 10000)
            cache.append_segment(0, 10000, "Independent words")
            cache.save_public_transcript([(0, 10000, "Publisher text")], duration_ms=10000,
                                         covered_ms=10000, complete=True, track_id="native")
        content = await self.run_job()
        evidence = json.loads(content[0]["text"])
        self.assertEqual(evidence["speech_status"], "complete")
        self.assertEqual(evidence["speech_evidence"], [{"start_s": 0, "end_s": 10, "text": "Independent words"}])
        self.assertEqual(evidence["frame_source"], "YouTube video frame")
        self.assertEqual(content[1]["text"], "Approx. 1.500 s")
        self.assertEqual(content[2]["type"], "input_image")
        self.transcribe.assert_not_awaited()

    async def test_empty_cache_recognizes_audio_without_reading_captions(self):
        async def download(_id, path):
            path.write_bytes(b"audio")
            return 100
        async def decode(_src, _start, _end, wav):
            wav.write_bytes(b"decoded")
        self.transcribe.return_value = "Fresh recording"
        with patch("youtube_long_audio._download", AsyncMock(side_effect=download)) as fetch, \
                patch("youtube_long_audio._duration_ms", AsyncMock(return_value=100000)), \
                patch("youtube_long_audio._decode", AsyncMock(side_effect=decode)), \
                patch("youtube_long_audio._silent_chunk", return_value=False), \
                patch("youtube_media_cache._VideoCache._public_track", side_effect=AssertionError):
            content = await self.run_job()
        self.assertEqual(json.loads(content[0]["text"])["speech_evidence"][0]["text"], "Fresh recording")
        fetch.assert_awaited_once()
        self.transcribe.assert_awaited_once()
        self.frames.assert_awaited_once()

    async def test_failed_asr_can_supply_visuals_and_partial_coverage_is_labelled(self):
        with patch.object(overview, "ensure_transcript", new=AsyncMock(side_effect=TimeoutError)):
            content = await self.run_job()
            self.assertEqual(json.loads(content[0]["text"])["speech_status"], "unavailable")
            with open_video(self.root, 101, VIDEO) as cache:
                cache.save_audio(self.audio, 10000)
                cache.save_public_transcript([(0, 5000, "Publisher prefix")], duration_ms=10000,
                                             covered_ms=5000, complete=False, track_id="partial")
                cache.append_segment(5000, 10000, "Independent tail", prefer_native=True)
                self.assertEqual(cache.segments(), [])
            self.frames.side_effect = YouTubePreviewUnavailable()
            content = await self.run_job()
            evidence = json.loads(content[0]["text"])
            self.assertEqual(evidence["speech_status"], "partial")
            self.assertEqual(evidence["speech_evidence"], [{"start_s": 5, "end_s": 10, "text": "Independent tail"}])
            self.assertEqual(evidence["frame_source"], "unavailable")
            self.assertEqual(len(content), 1)

    async def test_single_source_requests_do_not_invoke_the_other_source(self):
        with patch.object(overview, "ensure_transcript", new_callable=AsyncMock) as ensure:
            result = await self.run_job(speech=False)
            ensure.assert_not_called()
            self.policy.speech.assert_not_called()
            self.assertEqual(json.loads(result[0]["text"])["speech_status"], "not_requested")
        self.frames.reset_mock()
        with open_video(self.root, 101, VIDEO) as cache:
            cache.save_audio(self.audio, 10000)
            cache.append_segment(0, 10000, "")
        result = await self.run_job(visual=False)
        self.frames.assert_not_called()
        self.assertEqual(json.loads(result[0]["text"])["speech_status"], "no_spoken_words")

    async def test_disabled_and_revoked_tools_stop_all_delivery(self):
        with patch.object(overview, "ensure_transcript", new_callable=AsyncMock) as ensure:
            self.policy.visual.side_effect = PermissionError
            with self.assertRaises(PermissionError):
                await self.run_job()
            ensure.assert_not_called()
            self.policy.visual.side_effect = None
            ensure.side_effect = PermissionError
            with self.assertRaises(PermissionError):
                await self.run_job()
            self.frames.assert_not_called()

    def test_long_speech_evidence_includes_head_middle_and_tail_of_all_chunks(self):
        rows = [(i*1000, (i+1)*1000, "head " + "a"*550 + " middle " + "b"*550 + " tail") for i in range(48)]
        result, shortened = overview._speech_excerpts(rows)
        self.assertTrue(shortened)
        self.assertEqual([row["end_s"] for row in result], list(range(1, 49)))
        self.assertLessEqual(sum(len(r["text"]) for r in result), 24000)
        for row in result:
            for marker in ("head", "middle", "tail"):
                self.assertIn(marker, row["text"])
