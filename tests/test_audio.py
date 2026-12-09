import json
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

from nemo_transcribe_mcp.audio import _run_ffmpeg, normalize_to_pcm, parse_silences
from nemo_transcribe_mcp.plan import Silence


def test_normalize_makes_16khz_mono_pcm(tmp_path: Path) -> None:
    source = tmp_path / "stereo.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.3",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(source),
        ],
        check=True,
        capture_output=True,
    )
    dest = tmp_path / "norm.wav"
    normalize_to_pcm(source, dest)

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "json",
            str(dest),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "pcm_s16le"
    assert stream["sample_rate"] == "16000"
    assert stream["channels"] == 1


def test_parse_silences_reads_ffmpeg_pairs() -> None:
    log = (
        "silence_start: 1.0\n"
        "silence_end: 3.5 | silence_duration: 2.5\n"
        "[something else]\n"
        "silence_start: 10\n"
        "silence_end: 10.25 | silence_duration: 0.25\n"
    )
    assert parse_silences(log) == [
        Silence(1.0, 3.5),
        Silence(10, 10.25),
    ]


def test_normalize_to_pcm_slices_requested_start_and_end(tmp_path: Path) -> None:
    source = tmp_path / "three_seconds.wav"
    with wave.open(str(source), "w") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(44100)
        handle.writeframes(b"\x00\x00\x00\x00" * 44100 * 3)
    dest = tmp_path / "slice.wav"

    normalize_to_pcm(source, dest, start_s=1.0, end_s=2.0)

    with wave.open(str(dest), "r") as sliced:
        assert sliced.getnchannels() == 1
        assert sliced.getframerate() == 16000
        assert sliced.getsampwidth() == 2
        duration_s = sliced.getnframes() / sliced.getframerate()
        assert duration_s == pytest.approx(1.0, abs=0.05)

    with pytest.raises(ValueError, match="end_s"):
        normalize_to_pcm(source, dest, start_s=2.0, end_s=1.0)


def test_normalize_to_pcm_aborts_immediately_when_already_cancelled(tmp_path: Path) -> None:
    source = tmp_path / "clip.wav"
    with wave.open(str(source), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000)
    dest = tmp_path / "norm.wav"
    cancelled = threading.Event()
    cancelled.set()

    with pytest.raises(RuntimeError, match="aborted"):
        normalize_to_pcm(source, dest, cancelled=cancelled)

    assert not dest.exists()


def test_run_ffmpeg_terminates_subprocess_when_cancelled() -> None:
    cancelled = threading.Event()
    timer = threading.Timer(0.1, cancelled.set)
    timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="aborted"):
            _run_ffmpeg(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                cancelled=cancelled,
            )
    finally:
        timer.cancel()

    assert time.monotonic() - started < 2.0


def test_run_ffmpeg_raises_called_process_error_when_uncancelled() -> None:
    with pytest.raises(subprocess.CalledProcessError):
        _run_ffmpeg(
            [sys.executable, "-c", "import sys; sys.exit(3)"],
            cancelled=threading.Event(),
        )
