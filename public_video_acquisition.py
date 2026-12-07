"""Acquire a bounded public media file or a video identified by its publishing page."""
from __future__ import annotations

import asyncio
import json
import math
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
import re
from urllib.parse import parse_qsl, urljoin, urlsplit

from bs4 import BeautifulSoup
import httpx
from yt_dlp.utils import parse_m3u8_attributes

from mcp_servers.web import _is_blocked_russian_host
from media_acquisition import host_matches_domain, platform_from_url
from public_media_http import PublicMediaTransferError, bounded_chunks, pinned_get


PUBLIC_VIDEO_MAX_BYTES = 20_000_000
_PAGE_BYTES = 512_000
_DEADLINE = 30
_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?")
_HIDDEN_STYLE = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b", re.I)
_EXCLUDED_DOMAINS = (
    "localhost", "local", "internal", "home.arpa", "onion",
    "youtube-nocookie.com", "googlevideo.com", "ytimg.com", "tiktokcdn-us.com",
    "tiktokcdn-eu.com",
)


_YOUTUBE_EMBED_HOSTS = {"www.youtube.com", "youtube.com", "www.youtube-nocookie.com", "youtube-nocookie.com"}
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


class EmbeddedYouTubeVideo(Exception):
    """An explicitly published player that must use YouTube's own admission and acquisition."""

    def __init__(self, video_id):
        if not isinstance(video_id, str) or not _VIDEO_ID.fullmatch(video_id):
            raise ValueError("invalid YouTube player")
        self.video_id = video_id
        super().__init__("youtube_player")


def _youtube_embed_id(url):
    if len(url) > 8192:
        return None
    parts = urlsplit(url)
    if (parts.scheme != "https" or parts.hostname not in _YOUTUBE_EMBED_HOSTS
            or parts.netloc.lower() not in (parts.hostname, f"{parts.hostname}:443")
            or not parts.path.startswith("/embed/")):
        return None
    video_id = parts.path.removeprefix("/embed/")
    if (_VIDEO_ID.fullmatch(video_id) and not any(key.casefold() in {"list", "playlist", "video_ids", "v", "index"}
                                                  for key, _ in parse_qsl(parts.query, keep_blank_values=True))):
        return video_id
    return None


class PublicVideoUnavailable(Exception):
    """A fixed acquisition failure category, safe for routing to a user message."""

    def __init__(self, reason: str):
        codes = {"url", "not_found", "gone", "denied", "unavailable", "unsupported", "ambiguous",
                 "no_player", "platform_player", "limits", "timeout", "incomplete"}
        super().__init__(reason if reason in codes else "unavailable")


def normalize_public_video_url(raw: str) -> str | None:
    """Admit public HTTPS on its standard port without performing network I/O."""
    if not isinstance(raw, str) or not 1 <= len(raw) <= 8192 or not raw.isprintable():
        return None
    if any(character in raw for character in (" ", "\\")):
        return None
    try:
        parts = urlsplit(raw)
        if parts.scheme != "https" or not parts.hostname or parts.username is not None:
            return None
        if parts.port not in (None, 443):
            return None
        host = parts.hostname.rstrip(".").encode("idna").decode("ascii").lower()
        if not _HOST.fullmatch(host) or len(host) > 253 or _is_blocked_russian_host(host):
            return None
        if any(host_matches_domain(host, domain) for domain in _EXCLUDED_DOMAINS):
            return None
        normalized = parts._replace(netloc=host, fragment="").geturl()
        return normalized if platform_from_url(normalized) not in {"tiktok", "youtube"} else None
    except (UnicodeError, ValueError):
        return None


@asynccontextmanager
async def _open(url, before_call):
    for _ in range(4):
        url = normalize_public_video_url(url)
        if not url:
            raise PublicVideoUnavailable("url")
        before_call()
        async with pinned_get(url) as response:
            status = response.status_code
            if status in (301, 302, 303, 307, 308):
                location = response.headers.get("location")
                if not location:
                    raise PublicVideoUnavailable("unavailable")
                url = _join(url, location)
                continue
            if status in (401, 403, 407, 429, 451) or response.headers.get("cf-mitigated") == "challenge":
                raise PublicVideoUnavailable("denied")
            if status == 404:
                raise PublicVideoUnavailable("not_found")
            if status == 410:
                raise PublicVideoUnavailable("gone")
            if status != 200:
                raise PublicVideoUnavailable("unavailable")
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise PublicVideoUnavailable("unsupported")
            yield url, response
            return
    raise PublicVideoUnavailable("unavailable")


def _join(base, target):
    # urljoin trims controls and accepts malformed authorities on some Python versions.
    if not target or not target.isprintable() or target != target.strip() or "\\" in target:
        raise PublicVideoUnavailable("url")
    try:
        return urljoin(base, target)
    except ValueError:
        raise PublicVideoUnavailable("url") from None


_FILE_EXTENSIONS = (".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi")
_MEDIA_TYPES = ("video/mp4", "video/quicktime", "video/webm", "video/x-matroska", "video/x-msvideo")
_PLAYLIST_TYPES = ("application/vnd.apple.mpegurl", "application/x-mpegurl", "audio/mpegurl", "audio/x-mpegurl")


def is_direct_video_url(url):
    return urlsplit(url).path.lower().endswith((*_FILE_EXTENSIONS, ".m3u8"))


def _json_videos(soup):
    """Read VideoObject URLs as data, including nodes inside an article or @graph."""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            stack = [json.loads(script.string or "")]
        except (ValueError, RecursionError):
            continue
        while stack:
            item = stack.pop()
            if isinstance(item, list):
                stack.extend(item)
            if not isinstance(item, dict):
                continue
            kinds = item.get("@type", [])
            kinds = kinds if isinstance(kinds, list) else [kinds]
            if any(isinstance(k, str) and k.rsplit("/", 1)[-1] == "VideoObject" for k in kinds):
                yield item
            stack.extend(v for v in item.values() if isinstance(v, (dict, list)))


def _static_source(page: bytes, page_url: str):
    soup = BeautifulSoup(page, "html.parser")
    for inactive in soup.find_all(["template", "noscript", "textarea", "svg"]):
        inactive.decompose()
    for hidden in soup.select("[hidden], [aria-hidden=true]"):
        hidden.decompose()
    for hidden in soup.find_all(style=_HIDDEN_STYLE):
        hidden.decompose()
    players = soup.find_all("video", limit=2)
    if len(players) > 1:
        raise PublicVideoUnavailable("ambiguous")
    base = soup.find("base", href=True)
    base_url = _join(page_url, base["href"]) if base else page_url
    if players:
        player = players[0]
        if "nodownload" in str(player.get("controlslist", "")).lower().split():
            raise PublicVideoUnavailable("denied")
        source = player.get("src")
        if not source:
            candidates = player.find_all("source", src=True, recursive=False)
            def preference(tag):
                mime = tag.get("type", "").partition(";")[0].strip().lower()
                suffix = urlsplit(tag["src"]).path.lower()
                if mime == "video/mp4" or (not mime and suffix.endswith(".mp4")):
                    return 0
                if mime in _MEDIA_TYPES or mime in _PLAYLIST_TYPES or not mime:
                    return 1
                return 2
            best = min(candidates, key=preference, default=None)
            if best and preference(best) == 2:
                raise PublicVideoUnavailable("unsupported")
            source = best.get("src") if best else None
        if source:
            return _join(base_url, source), False

    def pick(values, player_page):
        urls = {_join(base_url, v) for v in values if isinstance(v, str) and v}
        if len(urls) > 1:
            identities = {_youtube_embed_id(u) for u in urls} if player_page else set()
            if len(identities) != 1 or None in identities:
                raise PublicVideoUnavailable("ambiguous")
        return (min(urls), player_page) if urls else None

    objects = list(_json_videos(soup))
    candidate = pick((o.get("contentUrl") for o in objects), False)
    if candidate:
        return candidate
    metadata = soup.find_all("meta", content=True)
    declarations = []
    for name in ("twitter:player:stream", "og:video:secure_url", "og:video:url", "og:video", "twitter:player"):
        declarations.append(([m["content"] for m in metadata if (m.get("property") or m.get("name")) == name],
                             name != "twitter:player:stream"))
    declarations.append(([o.get("embedUrl") for o in objects], True))
    frames = []
    for f in soup.find_all("iframe", src=True):
        allow = f.get("allow", "").lower()
        src = f["src"]
        if not src:
            continue
        if f.has_attr("allowfullscreen") or "picture-in-picture" in allow or "fullscreen" in allow:
            frames.append(src)
        else:
            try:
                if _youtube_embed_id(_join(base_url, src)):
                    frames.append(src)
            except (ValueError, PublicVideoUnavailable):
                continue
    declarations.append((frames, True))
    for values, player_page in declarations:
        if candidate := pick(values, player_page):
            url, player_page = candidate
            if player_page and (video_id := _youtube_embed_id(url)):
                # A cross-tool handoff requires a single identity across metadata and on-page players.
                for group, _ in declarations:
                    for v in group:
                        if isinstance(v, str) and v and _youtube_embed_id(_join(base_url, v)) != video_id:
                            raise PublicVideoUnavailable("ambiguous")
            return candidate
    return None


def _mime(response):
    return response.headers.get("content-type", "").partition(";")[0].strip().lower()


async def _write_video(response, destination, limit, cleanup):
    if _mime(response) not in (*_MEDIA_TYPES, "application/octet-stream"):
        raise PublicVideoUnavailable("unsupported")
    with destination.open("xb") as output:
        cleanup.callback(destination.unlink, missing_ok=True)
        async for block in bounded_chunks(response, limit):
            if output.tell() == 0 and not (block[4:8] == b"ftyp" or block.startswith(bytes.fromhex("1a45dfa3"))
                                           or (block[:4] == b"RIFF" and block[8:12] == b"AVI ")):
                raise PublicVideoUnavailable("unsupported")
            output.write(block)


def _playlist_sources(body, url, max_duration):
    try:
        lines = [v.strip() for v in body.decode("utf-8-sig").splitlines() if v.strip()]
    except UnicodeError:
        raise PublicVideoUnavailable("unsupported") from None
    if not lines or lines[0] != "#EXTM3U" or len(lines) > 2048:
        raise PublicVideoUnavailable("unsupported")
    variants, segments = [], []
    variant = segment = init = None
    elapsed = 0.0
    for line in lines[1:]:
        tag, _, value = line.partition(":")
        if tag in {"#EXT-X-KEY", "#EXT-X-SESSION-KEY"} and parse_m3u8_attributes(value).get("METHOD") != "NONE":
            raise PublicVideoUnavailable("denied")
        if tag in {"#EXT-X-BYTERANGE", "#EXT-X-DISCONTINUITY", "#EXT-X-I-FRAMES-ONLY", "#EXT-X-GAP"}:
            raise PublicVideoUnavailable("unsupported")
        if tag == "#EXT-X-STREAM-INF":
            variant = parse_m3u8_attributes(value)
        elif tag == "#EXT-X-MAP":
            attrs = parse_m3u8_attributes(value)
            if init or segments or "BYTERANGE" in attrs or not attrs.get("URI"):
                raise PublicVideoUnavailable("unsupported")
            init = _join(url, attrs["URI"])
        elif tag == "#EXTINF":
            try:
                segment = float(value.partition(",")[0])
            except ValueError:
                raise PublicVideoUnavailable("unsupported") from None
            if not math.isfinite(segment) or segment <= 0:
                raise PublicVideoUnavailable("unsupported")
        elif not line.startswith("#"):
            if variant is not None:
                rate = variant.get("BANDWIDTH", "")
                codecs = variant.get("CODECS", "").lower().split(",")
                video = bool(variant.get("RESOLUTION")) or any(
                    c.strip().startswith(("avc", "hev", "hvc", "vp8", "vp9", "vp09", "av01", "dvh")) for c in codecs)
                audio_only = all(c.strip().startswith(("mp4a", "ac-3", "ec-3", "opus", "flac")) for c in codecs)
                if (not variant.get("AUDIO") and not audio_only and rate.isascii() and rate.isdecimal()
                        and len(rate) <= 12):
                    variants.append((not video, int(rate), _join(url, line)))
                variant = None
            elif segment is not None:
                segments.append(_join(url, line))
                elapsed += segment
                segment = None
            else:
                raise PublicVideoUnavailable("unsupported")
    if variants and not segments:
        return min(variants)[-1], []
    if not segments or "#EXT-X-ENDLIST" not in lines or variants or segment is not None or variant is not None:
        raise PublicVideoUnavailable("unsupported")
    if elapsed > max_duration or len(segments) > 100:
        raise PublicVideoUnavailable("limits")
    return None, ([init] if init else []) + segments


def _is_playlist(response, url):
    return (_mime(response) in _PLAYLIST_TYPES or
            (urlsplit(url).path.lower().endswith(".m3u8") and _mime(response) in
             ("text/plain", "application/octet-stream")))


async def _read_playlist(response):
    return b"".join([part async for part in bounded_chunks(response, _PAGE_BYTES)])


async def _write_playlist(body, url, destination, limit, max_duration, before_call, cleanup):
    variant, parts = _playlist_sources(body, url, max_duration)
    if variant:
        async with _open(variant, before_call) as (final_url, response):
            if not _is_playlist(response, final_url):
                raise PublicVideoUnavailable("unsupported")
            variant, parts = _playlist_sources(await _read_playlist(response), final_url, max_duration)
        if variant:
            raise PublicVideoUnavailable("unsupported")
    with destination.open("xb") as output:
        cleanup.callback(destination.unlink, missing_ok=True)
        for part in parts:
            async with _open(part, before_call) as (_, response):
                first = True
                async for data in bounded_chunks(response, limit - output.tell()):
                    if first and not (data[4:8] in (b"ftyp", b"styp", b"moof", b"sidx", b"emsg")
                                      or (len(data) >= 188 and data[0] == 0x47)):
                        raise PublicVideoUnavailable("unsupported")
                    first = False
                    output.write(data)


async def _acquire(url, destination, limit, max_duration, before_call, cleanup):
    allow_page = True
    # A publishing page may refer to one HTML player which in turn names the actual media.
    for depth in range(3):
        async with _open(url, before_call) as (page_url, response):
            if _is_playlist(response, page_url):
                playlist = await _read_playlist(response)
                break
            if _mime(response) != "text/html":
                await _write_video(response, destination, limit, cleanup)
                return
            if not allow_page or depth >= 2 or any(is_direct_video_url(v) for v in (url, page_url)):
                raise PublicVideoUnavailable("unsupported")
            page = bytearray()
            async for block in bounded_chunks(response, _PAGE_BYTES):
                page.extend(block)
        source = await asyncio.to_thread(_static_source, bytes(page), page_url)
        if not source:
            raise PublicVideoUnavailable("no_player")
        url, allow_page = source
        if allow_page and (video_id := _youtube_embed_id(url)):
            before_call()
            raise EmbeddedYouTubeVideo(video_id)
        host = urlsplit(url).hostname or ""
        if allow_page and (platform_from_url(url) in {"tiktok", "youtube"} or host_matches_domain(host, "youtube-nocookie.com")):
            raise PublicVideoUnavailable("platform_player")
    await _write_playlist(playlist, page_url, destination, limit, max_duration, before_call, cleanup)


async def fetch_public_video(url: str, destination: Path, *, max_bytes: int, max_duration: int,
                             before_call=lambda: None) -> None:
    """Write one bounded local video. The caller's frame session enforces actual duration before inference."""
    limit = min(max_bytes, PUBLIC_VIDEO_MAX_BYTES)
    if limit <= 0 or max_duration <= 0:
        raise PublicVideoUnavailable("limits")
    try:
        with ExitStack() as cleanup:
            async with asyncio.timeout(_DEADLINE):
                await _acquire(url, destination, limit, max_duration, before_call, cleanup)
                before_call()
            cleanup.pop_all()
    except PublicMediaTransferError as exc:
        reason = {"size": "limits", "incomplete": "incomplete", "address": "url"}.get(str(exc), "unavailable")
        raise PublicVideoUnavailable(reason) from None
    except (TimeoutError, httpx.TimeoutException):
        raise PublicVideoUnavailable("timeout") from None
    except (httpx.HTTPError, OSError, ValueError):
        raise PublicVideoUnavailable("unavailable") from None
