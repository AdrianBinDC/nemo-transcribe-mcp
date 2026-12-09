import subprocess
import threading
from pathlib import Path
from typing import Any

from nemo_transcribe_mcp.plan import Silence


def _run_ffmpeg(
    command: list[str],
    *,
    cancelled: threading.Event | None = None,
    text: bool = False,
) -> subprocess.CompletedProcess[Any]:
    if cancelled is None:
        return subprocess.run(command, check=True, capture_output=True, text=text)
    if cancelled.is_set():
        raise RuntimeError("aborted")
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=text,
    ) as proc:
        while True:
            try:
                stdout, stderr = proc.communicate(timeout=0.05)
                break
            except subprocess.TimeoutExpired:
                if cancelled.is_set():
                    proc.terminate()
                    try:
                        proc.communicate(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.communicate()
                    raise RuntimeError("aborted") from None
        if cancelled.is_set():
            raise RuntimeError("aborted")
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, command, output=stdout, stderr=stderr
            )
        return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


def normalize_to_pcm(
    source: Path,
    dest: Path,
    *,
    max_seconds: float | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    cancelled: threading.Event | None = None,
) -> None:
    if start_s is not None and end_s is not None and end_s < start_s:
        raise ValueError("end_s must be greater than or equal to start_s")
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-threads",
        "2",
    ]
    if start_s is not None:
        command.extend(["-ss", f"{start_s:.3f}"])
    duration_s: float | None = None
    if end_s is not None:
        duration_s = end_s - (start_s or 0.0)
    if max_seconds is not None:
        duration_s = max_seconds if duration_s is None else min(duration_s, max_seconds)
    if duration_s is not None:
        command.extend(["-t", f"{duration_s:.3f}"])
    command.extend(
        [
            "-i",
            str(source),
            "-vn",
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dest),
        ]
    )
    _run_ffmpeg(command, cancelled=cancelled)


def detect_silences(
    path: Path,
    *,
    noise_db: float = -35,
    min_silence_s: float = 0.5,
    cancelled: threading.Event | None = None,
) -> list[Silence]:
    proc = _run_ffmpeg(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            f"silencedetect=noise={noise_db}dB:d={min_silence_s}",
            "-f",
            "null",
            "-",
        ],
        cancelled=cancelled,
        text=True,
    )
    return parse_silences(proc.stderr)


def slice_pcm(
    source: Path,
    dest: Path,
    start_s: float,
    end_s: float,
    *,
    cancelled: threading.Event | None = None,
) -> None:
    _run_ffmpeg(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{start_s:.3f}",
            "-to",
            f"{end_s:.3f}",
            "-i",
            str(source),
            "-c:a",
            "pcm_s16le",
            str(dest),
        ],
        cancelled=cancelled,
    )


def parse_silences(log: str) -> list[Silence]:
    pending: list[float] = []
    found: list[Silence] = []
    for line in log.splitlines():
        if "silence_start:" in line:
            pending.append(float(line.split("silence_start:", 1)[1].split()[0]))
        elif "silence_end:" in line and pending:
            end_s = float(line.split("silence_end:", 1)[1].split()[0])
            found.append(Silence(pending.pop(0), end_s))
    return found
