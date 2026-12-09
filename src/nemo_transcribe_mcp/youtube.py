import os
import re
import shutil
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from platformdirs import user_data_dir


def _data_root(work_root: Path | None = None) -> Path:
    if work_root is not None:
        work_root.mkdir(parents=True, exist_ok=True)
        return work_root
    work = os.environ.get("WORK_ROOT", "").strip()
    if work:
        root = Path(work)
        root.mkdir(parents=True, exist_ok=True)
        return root
    return Path(user_data_dir("nemo-transcribe-mcp", ensure_exists=True))


_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_TEMP_SUFFIXES = {".part", ".ytdl", ".tmp", ".temp"}
_LOCKS_GUARD = threading.Lock()
_VIDEO_LOCKS: dict[str, threading.Lock] = {}


def _video_lock(video: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _VIDEO_LOCKS.get(video)
        if lock is None:
            lock = threading.Lock()
            _VIDEO_LOCKS[video] = lock
        return lock


def _ready_audio(folder: Path) -> Path | None:
    for path in sorted(folder.glob("audio.*")):
        if not path.is_file():
            continue
        suffixes = [part.lower() for part in path.suffixes]
        if any(suffix in _TEMP_SUFFIXES or suffix.startswith(".part") for suffix in suffixes):
            continue
        return path
    return None


def video_id(url: str) -> str | None:
    if not _youtube(url):
        return None
    parsed = urlparse(url.strip())
    host = _host(parsed.hostname or "")
    if host == "youtu.be":
        candidate = parsed.path.strip("/").split("/")[0]
        return candidate if _ID.fullmatch(candidate) else None
    query = parse_qs(parsed.query).get("v", [""])[0]
    if _ID.fullmatch(query):
        return query
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"} and _ID.fullmatch(parts[1]):
        return parts[1]
    return None


def resolve_audio(
    path: str, fetch: Callable[[str], Path], *, audio_root: Path | None = None
) -> Path:
    text = path.strip()
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"}:
        raw = Path(text).expanduser()
        if audio_root is None:
            return raw
        root = audio_root.expanduser().resolve()
        candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"Audio path must be inside {root}")
        return candidate
    if video_id(text) is None:
        if _youtube(text):
            raise ValueError("This YouTube link has no video.")
        raise ValueError("Only a YouTube link works. Pass a file path for other audio.")
    return fetch(text)


def download_youtube(url: str, *, work_root: Path | None = None) -> Path:
    found = video_id(url)
    if found is None:
        raise ValueError("This YouTube link has no video.")
    with _video_lock(found):
        folder = _data_root(work_root) / "youtube" / found
        folder.mkdir(parents=True, exist_ok=True)
        cached = _ready_audio(folder)
        if cached is not None:
            return cached
        import yt_dlp

        staging = Path(tempfile.mkdtemp(prefix=".dl-", dir=folder))
        try:
            options = {
                "format": "bestaudio/best",
                "outtmpl": str(staging / "audio.%(ext)s"),
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
            }
            try:
                with yt_dlp.YoutubeDL(options) as client:
                    client.extract_info(url, download=True)
            except Exception as exc:
                raise ValueError(f"YouTube download failed: {exc}") from exc
            downloaded = _ready_audio(staging)
            if downloaded is None:
                raise ValueError("YouTube did not return an audio file.")
            target = folder / downloaded.name
            os.replace(downloaded, target)
            return target
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def _host(hostname: str) -> str:
    if hostname.startswith("www."):
        return hostname[4:]
    return hostname


def _youtube(url: str) -> bool:
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and _host(parsed.hostname or "") in _HOSTS
