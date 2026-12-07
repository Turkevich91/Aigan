"""Build evidence from a public YouTube recording without using its published captions."""
from __future__ import annotations

import base64
import json
from pathlib import Path

from youtube_long_audio import _disk, ensure_transcript
from youtube_media_cache import CacheUnavailable, open_video
from youtube_timestamp_frames import YouTubePreviewUnavailable, youtube_frames


class YouTubeOverviewUnavailable(Exception):
    """The requested media provided neither frames nor speech evidence."""


def _speech_excerpts(segments, budget=24000):
    """Use bounded excerpts from throughout a long recording, retaining real chunk boundaries."""
    rows = [(start, end, text) for start, end, text in segments if text.strip()]
    if not rows:
        return [], False
    # Normally there is one ASR chunk per five minutes. Older mixed-source entries
    # can split those chunks further when fresh recognition fills missing ranges.
    shortened = len(rows) > 64
    if shortened:
        rows = [rows[round(i * (len(rows) - 1) / 63)] for i in range(64)]
    quota = budget // len(rows)
    truncate = sum(len(text) for _, _, text in rows) > budget
    result = []
    for start, end, text in rows:
        if truncate and len(text) > quota:
            width = (quota - 6) // 3
            middle = (len(text) - width) // 2
            text = " … ".join((text[:width], text[middle:middle + width], text[-width:]))
            shortened = True
        result.append({"start_s": start / 1000, "end_s": end / 1000, "text": text})
    return result, shortened


def _frame_parts(frames):
    content = []
    for frame in frames:
        if not 0 < frame.path.stat().st_size <= 2_000_000:
            raise CacheUnavailable("invalid cached frame size")
        data = base64.b64encode(frame.path.read_bytes()).decode("ascii")
        content.extend([{"type": "input_text", "text": f"Approx. {frame.timestamp_ms / 1000:.3f} s"},
                        {"type": "input_image", "image_url": "data:image/jpeg;base64," + data}])
    return content


async def youtube_overview_content(video_id, *, question, root: Path, chat_id, transcribe, check_allowed,
                                   check_speech, check_visual, speech=True, visual=True):
    """Return one multimodal model input. Frame bytes are read under the private chat/video lock."""
    if not (speech or visual):
        raise ValueError("at least one evidence source is required")

    def check_request():
        check_allowed()
        if speech:
            check_speech()
        if visual:
            check_visual()

    check_request()
    guard = open_video(root, chat_id, video_id)
    try:
        cache = await _disk(guard.__enter__)
        speech_status = "not_requested"
        segments = []
        if speech:
            try:
                await ensure_transcript(cache, video_id, transcribe=transcribe, before_call=check_request,
                                        prefer_native=False)
            except (PermissionError, CacheUnavailable):
                raise
            except Exception:
                # Preserve any independent ASR chunks completed before a provider/transfer failure.
                check_request()
                speech_status = "partial"
            else:
                speech_status = "complete"
            segments, shortened = _speech_excerpts(await _disk(cache.speech_ranges))
            if not segments:
                speech_status = "no_spoken_words" if speech_status == "complete" else "unavailable"
            elif shortened:
                speech_status += "_excerpts"

        frames = ()
        if visual:
            try:
                frames = await youtube_frames(video_id, None, cache, before_call=check_request)
            except YouTubePreviewUnavailable:
                check_request()
        if not frames and (speech_status in {"not_requested", "unavailable"}):
            raise YouTubeOverviewUnavailable("requested audio and visual evidence unavailable")

        evidence = {"request": question, "speech_status": speech_status, "speech_evidence": segments,
                    "frame_source": frames[0].origin_label if frames else ("unavailable" if visual else "not_requested"),
                    "coverage": "Images are sparse chronological samples. Speech times refer to ASR chunks."}
        check_request()
        parts = await _disk(_frame_parts, frames)
        text = json.dumps(evidence, ensure_ascii=False)
        return [{"type": "input_text", "text": text}, *parts]
    finally:
        await _disk(guard.__exit__, None, None, None)
