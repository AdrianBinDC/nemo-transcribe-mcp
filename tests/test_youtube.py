import concurrent.futures
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from nemo_transcribe_mcp.cli import build_server
from nemo_transcribe_mcp.config import Config
from nemo_transcribe_mcp.jobs import Jobs
from nemo_transcribe_mcp.youtube import download_youtube, resolve_audio, video_id

_SHORT = "https://www.youtube.com/shorts/abcdefghijk"


def test_video_id_reads_a_short_a_watch_link_and_a_short_link() -> None:
    assert video_id("https://www.youtube.com/shorts/abcdefghijk") == "abcdefghijk"
    assert video_id("https://www.youtube.com/watch?v=abcdefghijk") == "abcdefghijk"
    assert video_id("https://youtu.be/abcdefghijk") == "abcdefghijk"
    assert video_id("https://m.youtube.com/watch?v=abcdefghijk&t=3") == "abcdefghijk"


def test_a_playlist_link_has_no_video() -> None:
    assert video_id("https://www.youtube.com/playlist?list=PL123") is None


def test_other_links_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Only a YouTube link works"):
        resolve_audio("https://example.com/talk.mp3", lambda url: tmp_path / "audio.m4a")


def test_a_youtube_link_without_a_video_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no video"):
        resolve_audio(
            "https://www.youtube.com/playlist?list=PL123", lambda url: tmp_path / "audio.m4a"
        )


def test_a_file_path_is_left_alone(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    assert resolve_audio(str(audio), lambda url: tmp_path / "nope") == audio


def test_audio_root_accepts_relative_and_absolute_paths_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "audio"
    nested = root / "sub"
    nested.mkdir(parents=True)
    clip = nested / "clip.wav"
    clip.write_bytes(b"audio")

    assert resolve_audio("sub/clip.wav", lambda url: tmp_path / "nope", audio_root=root) == (
        clip.resolve()
    )
    assert resolve_audio(str(clip), lambda url: tmp_path / "nope", audio_root=root) == (
        clip.resolve()
    )


def test_audio_root_rejects_traversal_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "audio"
    root.mkdir()
    (tmp_path / "secret.wav").write_bytes(b"secret")

    with pytest.raises(ValueError, match="Audio path must be inside"):
        resolve_audio("../secret.wav", lambda url: tmp_path / "nope", audio_root=root)


def test_audio_root_rejects_absolute_path_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "audio"
    root.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"secret")

    with pytest.raises(ValueError, match="Audio path must be inside"):
        resolve_audio(str(outside), lambda url: tmp_path / "nope", audio_root=root)


def test_audio_root_rejects_symlink_pointing_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "audio"
    root.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"secret")
    escape = root / "escape.wav"
    escape.symlink_to(outside)

    with pytest.raises(ValueError, match="Audio path must be inside"):
        resolve_audio("escape.wav", lambda url: tmp_path / "nope", audio_root=root)


def test_audio_root_still_allows_youtube_links(tmp_path: Path) -> None:
    root = tmp_path / "audio"
    root.mkdir()
    downloaded = tmp_path / "work" / "audio.m4a"

    assert resolve_audio(_SHORT, lambda url: downloaded, audio_root=root) == downloaded


@pytest.mark.anyio
async def test_build_server_enforces_audio_root(tmp_path: Path) -> None:
    root = tmp_path / "audio"
    root.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"secret")
    inside = root / "clip.wav"
    inside.write_bytes(b"audio")
    seen: list[Path] = []

    def piece(path, settings, start, end, cancelled, work) -> str:
        seen.append(path)
        return "ok"

    jobs = Jobs(
        tmp_path / "jobs.db",
        plan=lambda path, settings, work: [(0.0, 1.0)],
        transcribe_piece=piece,
    )
    server = build_server(
        jobs,
        Config(
            base_url="http://127.0.0.1:8010/v1",
            model="m",
            api_key="",
            audio_root=str(root),
        ),
    )
    try:
        with pytest.raises(Exception) as raised:
            await server.call_tool("transcribe", {"path": str(outside), "wait_seconds": 1})
        assert "Audio path must be inside" in str(raised.value.__cause__)

        text = (
            (await server.call_tool("transcribe", {"path": "clip.wav", "wait_seconds": 2}))
            .content[0]
            .text
        )
        assert text == "ok"
        assert seen == [inside.resolve()]
    finally:
        jobs.close()


@pytest.mark.anyio
async def test_transcribe_saves_a_youtube_link_before_the_job(tmp_path: Path) -> None:
    saved = tmp_path / "audio.m4a"
    seen: list[Path] = []

    def fetch(url: str) -> Path:
        assert url == _SHORT
        saved.write_bytes(b"audio")
        return saved

    def piece(path, settings, start, end, cancelled, work) -> str:
        seen.append(path)
        return "hello"

    jobs = Jobs(
        tmp_path / "jobs.db",
        plan=lambda path, settings, work: [(0.0, 1.0)],
        transcribe_piece=piece,
    )
    server = build_server(
        jobs,
        Config(base_url="http://127.0.0.1:8010/v1", model="m", api_key=""),
        fetch_youtube=fetch,
    )
    text = (
        (await server.call_tool("transcribe", {"path": _SHORT, "wait_seconds": 2})).content[0].text
    )
    assert text == "hello"
    assert seen == [saved]
    jobs.close()


@pytest.mark.anyio
async def test_transcribe_tells_the_caller_when_the_link_is_not_youtube(tmp_path: Path) -> None:
    jobs = Jobs(
        tmp_path / "jobs.db",
        plan=lambda path, settings, work: [(0.0, 1.0)],
        transcribe_piece=lambda *args: "nope",
    )
    server = build_server(jobs, Config(base_url="http://127.0.0.1:8010/v1", model="m", api_key=""))
    with pytest.raises(ToolError) as raised:
        await server.call_tool(
            "transcribe", {"path": "https://example.com/talk.mp3", "wait_seconds": 1}
        )
    assert not isinstance(raised.value, UnexpectedToolError)
    assert "Only a YouTube link works. Pass a file path for other audio." in str(raised.value)
    jobs.close()


def _fake_yt_dlp(monkeypatch: pytest.MonkeyPatch, on_download) -> None:
    class FakeYoutubeDL:
        def __init__(self, options: dict[str, object]) -> None:
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def extract_info(self, url: str, download: bool = True) -> dict[str, object]:
            assert download is True
            on_download(self.options, url)
            return {}

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYoutubeDL))


def test_download_youtube_respects_work_root_without_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WORK_ROOT", raising=False)
    work_root = tmp_path / "custom-work"
    seen_staging: list[Path] = []

    def on_download(options: dict[str, object], url: str) -> None:
        assert url == _SHORT
        staging = Path(str(options["outtmpl"])).parent
        seen_staging.append(staging)
        assert staging.name.startswith(".dl-")
        (staging / "audio.m4a").write_bytes(b"audio-bytes")

    _fake_yt_dlp(monkeypatch, on_download)

    saved = download_youtube(_SHORT, work_root=work_root)

    expected = work_root / "youtube" / "abcdefghijk" / "audio.m4a"
    assert saved == expected
    assert saved.read_bytes() == b"audio-bytes"
    assert seen_staging and not seen_staging[0].exists()


def test_download_youtube_ignores_part_and_ytdl_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WORK_ROOT", raising=False)
    folder = tmp_path / "youtube" / "abcdefghijk"
    folder.mkdir(parents=True)
    (folder / "audio.webm.part").write_bytes(b"partial")
    (folder / "audio.webm.ytdl").write_bytes(b"meta")
    (folder / "audio.tmp").write_bytes(b"temp")
    (folder / "audio.m4a.temp").write_bytes(b"temp2")
    calls = 0

    def on_download(options: dict[str, object], url: str) -> None:
        nonlocal calls
        calls += 1
        staging = Path(str(options["outtmpl"])).parent
        assert staging.parent == folder
        assert staging.name.startswith(".dl-")
        (staging / "audio.webm.part").write_bytes(b"partial-in-staging")
        (staging / "audio.webm").write_bytes(b"complete-audio")

    _fake_yt_dlp(monkeypatch, on_download)

    first = download_youtube(_SHORT, work_root=tmp_path)
    second = download_youtube(_SHORT, work_root=tmp_path)

    assert first == folder / "audio.webm"
    assert second == first
    assert first.read_bytes() == b"complete-audio"
    assert calls == 1
    assert list(folder.glob(".dl-*")) == []


def test_download_youtube_cleans_staging_on_failure_without_poisoning_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WORK_ROOT", raising=False)
    folder = tmp_path / "youtube" / "abcdefghijk"

    def fail_download(options: dict[str, object], url: str) -> None:
        staging = Path(str(options["outtmpl"])).parent
        (staging / "audio.webm.part").write_bytes(b"partial")
        raise RuntimeError("network reset")

    _fake_yt_dlp(monkeypatch, fail_download)

    with pytest.raises(ValueError, match="YouTube download failed: network reset"):
        download_youtube(_SHORT, work_root=tmp_path)

    assert list(folder.glob("audio.*")) == []
    assert list(folder.glob(".dl-*")) == []

    def partial_only(options: dict[str, object], url: str) -> None:
        staging = Path(str(options["outtmpl"])).parent
        (staging / "audio.webm.part").write_bytes(b"still-incomplete")

    _fake_yt_dlp(monkeypatch, partial_only)

    with pytest.raises(ValueError, match="YouTube did not return an audio file."):
        download_youtube(_SHORT, work_root=tmp_path)

    assert list(folder.glob("audio.*")) == []
    assert list(folder.glob(".dl-*")) == []


def test_download_youtube_serializes_concurrent_requests_for_same_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WORK_ROOT", raising=False)
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def slow_download(options: dict[str, object], url: str) -> None:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(timeout=5)
        staging = Path(str(options["outtmpl"])).parent
        (staging / "audio.m4a").write_bytes(b"once")

    _fake_yt_dlp(monkeypatch, slow_download)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(download_youtube, _SHORT, work_root=tmp_path)
        assert started.wait(timeout=5)
        second = pool.submit(download_youtube, _SHORT, work_root=tmp_path)
        time.sleep(0.05)
        release.set()
        results = [first.result(timeout=5), second.result(timeout=5)]

    expected = tmp_path / "youtube" / "abcdefghijk" / "audio.m4a"
    assert results == [expected, expected]
    assert calls == 1


@pytest.mark.anyio
async def test_build_server_forwards_config_work_root_to_youtube_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WORK_ROOT", raising=False)
    work_root = tmp_path / "server-work"
    seen: list[Path] = []

    def on_download(options: dict[str, object], url: str) -> None:
        assert url == _SHORT
        staging = Path(str(options["outtmpl"])).parent
        (staging / "audio.m4a").write_bytes(b"server-audio")

    _fake_yt_dlp(monkeypatch, on_download)

    def piece(path, settings, start, end, cancelled, work) -> str:
        seen.append(path)
        return "transcribed"

    jobs = Jobs(
        tmp_path / "jobs.db",
        plan=lambda path, settings, work: [(0.0, 1.0)],
        transcribe_piece=piece,
    )
    server = build_server(
        jobs,
        Config(
            base_url="http://127.0.0.1:8010/v1",
            model="m",
            api_key="",
            work_root=str(work_root),
        ),
    )
    try:
        text = (
            (await server.call_tool("transcribe", {"path": _SHORT, "wait_seconds": 2}))
            .content[0]
            .text
        )
        expected = work_root / "youtube" / "abcdefghijk" / "audio.m4a"
        assert text == "transcribed"
        assert seen == [expected]
        assert expected.read_bytes() == b"server-audio"
    finally:
        jobs.close()
