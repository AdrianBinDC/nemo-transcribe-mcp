import base64
import concurrent.futures
import contextlib
import json
import os
import secrets
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx

from nemo_transcribe_mcp.audio import detect_silences, normalize_to_pcm, slice_pcm
from nemo_transcribe_mcp.config import Config
from nemo_transcribe_mcp.logsetup import get_logger
from nemo_transcribe_mcp.plan import (
    Piece,
    plan_pieces,
    speech_window,
    stitch_transcripts,
)
from nemo_transcribe_mcp.prompts import prompt_for
from nemo_transcribe_mcp.tokens import QA_MAX_TOKENS, output_token_cap

HARD_MAX_S = 3300
SPLIT_OVERLAP_S = 10.0
_RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
_NORM_LOCKS_GUARD = threading.Lock()
_NORM_LOCKS: dict[Path, tuple[threading.Lock, int]] = {}
log = get_logger("transcribe")


@contextlib.contextmanager
def _path_lock(path: Path) -> Iterator[None]:
    key = path.resolve()
    with _NORM_LOCKS_GUARD:
        lock, count = _NORM_LOCKS.get(key, (threading.Lock(), 0))
        _NORM_LOCKS[key] = (lock, count + 1)
    try:
        with lock:
            yield
    finally:
        with _NORM_LOCKS_GUARD:
            current_lock, current_count = _NORM_LOCKS[key]
            if current_count <= 1:
                del _NORM_LOCKS[key]
            else:
                _NORM_LOCKS[key] = (current_lock, current_count - 1)


def _ensure_normalized_wav(
    source: Path,
    wav_path: Path,
    *,
    cancelled: threading.Event | None = None,
) -> None:
    if wav_path.is_file():
        return
    with _path_lock(wav_path):
        if wav_path.is_file():
            return
        tmp_wav = wav_path.with_name(f".{wav_path.stem}-{secrets.token_hex(6)}.wav")
        try:
            normalize_to_pcm(source, tmp_wav, cancelled=cancelled)
            os.replace(tmp_wav, wav_path)
        except BaseException:
            tmp_wav.unlink(missing_ok=True)
            raise


class IncompleteTranscript(Exception):
    def __init__(self, text: str) -> None:
        self.text = text
        super().__init__("transcript was cut off")


def _duration_s(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(json.loads(proc.stdout)["format"]["duration"])


def _pieces_for(
    path: Path,
    duration_s: float,
    hard_max_s: float,
    speakers: bool,
    *,
    cancelled: threading.Event | None = None,
) -> list[Piece]:
    if duration_s <= hard_max_s:
        return [Piece(0.0, duration_s)]
    silences = (
        detect_silences(path) if cancelled is None else detect_silences(path, cancelled=cancelled)
    )
    pieces = plan_pieces(duration_s, silences, hard_max_s=hard_max_s, speakers=speakers)
    if any(piece.follows_hard_cut for piece in pieces):
        silences = (
            detect_silences(path, noise_db=-30, min_silence_s=0.3)
            if cancelled is None
            else detect_silences(path, noise_db=-30, min_silence_s=0.3, cancelled=cancelled)
        )
        pieces = plan_pieces(duration_s, silences, hard_max_s=hard_max_s, speakers=speakers)
    return pieces


def _wait_for_retry(delay: float, cancelled: threading.Event | None) -> None:
    if cancelled is None:
        time.sleep(delay)
        return
    if cancelled.wait(delay):
        raise RuntimeError("aborted")


def answer_text(message: dict[str, object], *, show_reasoning: bool) -> str:
    content = message.get("content")
    if not isinstance(content, str):
        raise TypeError("model content was not text")
    reasoning = message.get("reasoning_content")
    if show_reasoning and isinstance(reasoning, str) and reasoning.strip():
        return f"{reasoning.strip()}\n\n{content}"
    return content


def _post_transcript(
    client: httpx.Client,
    config: Config,
    url: str,
    headers: dict[str, str],
    wav: bytes,
    duration_s: float,
    style: str,
    prompt: str | None = None,
    system: str | None = None,
    reasoning: bool = False,
    show_reasoning: bool = False,
    *,
    cancelled: threading.Event | None = None,
    max_attempts: int = 3,
    retry_backoff_s: float = 0.5,
) -> str:
    user_text = prompt if prompt is not None else prompt_for(style)
    audio_part = {
        "type": "audio_url",
        "audio_url": {"url": "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")},
    }
    messages: list[dict[str, object]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": [{"type": "text", "text": user_text}, audio_part]})
    if reasoning:
        payload: dict[str, object] = {
            "model": config.model,
            "messages": messages,
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": QA_MAX_TOKENS,
            "seed": 0,
            "top_k": -1,
            "thinking_token_budget": 17408,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_budget": 16384},
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
        }
    else:
        payload = {
            "model": config.model,
            "messages": messages,
            "temperature": 0,
            "top_p": 1.0,
            "max_tokens": output_token_cap(duration_s),
            "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
        }
    attempt = 0
    while True:
        if cancelled is not None and cancelled.is_set():
            raise RuntimeError("aborted")
        try:
            response = client.post(url, json=payload, headers=headers)
        except httpx.TransportError as exc:
            if cancelled is not None and cancelled.is_set():
                raise RuntimeError("aborted") from None
            if attempt + 1 >= max_attempts:
                raise
            delay = retry_backoff_s * (2**attempt)
            log.warning(
                "request_retry",
                attempt=attempt + 1,
                delay_s=delay,
                error=type(exc).__name__,
            )
            _wait_for_retry(delay, cancelled)
            attempt += 1
            continue
        if response.status_code in _RETRYABLE_STATUS and attempt + 1 < max_attempts:
            delay = retry_backoff_s * (2**attempt)
            log.warning(
                "request_retry",
                attempt=attempt + 1,
                delay_s=delay,
                status_code=response.status_code,
            )
            _wait_for_retry(delay, cancelled)
            attempt += 1
            continue
        response.raise_for_status()
        break
    choice = response.json()["choices"][0]
    message = choice["message"]
    if not isinstance(message, dict):
        raise TypeError("model content was not text")
    finish_reason = choice.get("finish_reason")
    content = message.get("content")
    if not isinstance(content, str):
        if finish_reason == "length":
            reasoning = message.get("reasoning_content")
            partial = reasoning.strip() if isinstance(reasoning, str) else ""
            raise IncompleteTranscript(partial)
        raise TypeError("model content was not text")
    text = answer_text(message, show_reasoning=show_reasoning)
    if finish_reason == "length":
        raise IncompleteTranscript(text)
    return text


def _transcribe_span(
    client: httpx.Client,
    config: Config,
    url: str,
    headers: dict[str, str],
    source: Path,
    work: Path,
    start_s: float,
    end_s: float,
    label: str,
    *,
    can_split: bool,
    style: str,
    prompt: str | None = None,
    system: str | None = None,
    reasoning: bool = False,
    show_reasoning: bool = False,
    cancelled: threading.Event | None = None,
) -> str:
    dest = work / f"{label}.wav"
    slice_pcm(source, dest, start_s, end_s, cancelled=cancelled)
    audio_s = _duration_s(dest)
    started = time.monotonic()
    try:
        text = _post_transcript(
            client,
            config,
            url,
            headers,
            dest.read_bytes(),
            audio_s,
            style,
            prompt,
            system,
            reasoning,
            show_reasoning,
            cancelled=cancelled,
        )
    except IncompleteTranscript:
        log.warning("request_cut_off", audio_s=round(audio_s, 3))
        if not can_split or reasoning:
            raise
        mid_s = start_s + (end_s - start_s) / 2
        overlap_s = min(SPLIT_OVERLAP_S, (mid_s - start_s) / 2)
        left = _transcribe_span(
            client,
            config,
            url,
            headers,
            source,
            work,
            start_s,
            mid_s,
            f"{label}a",
            can_split=False,
            style=style,
            prompt=prompt,
            system=system,
            show_reasoning=show_reasoning,
            cancelled=cancelled,
        )
        right = _transcribe_span(
            client,
            config,
            url,
            headers,
            source,
            work,
            mid_s - overlap_s,
            end_s,
            f"{label}b",
            can_split=False,
            style=style,
            prompt=prompt,
            system=system,
            show_reasoning=show_reasoning,
            cancelled=cancelled,
        )
        return stitch_transcripts([left, right])
    log.info(
        "request_done",
        audio_s=round(audio_s, 3),
        duration_ms=round((time.monotonic() - started) * 1000, 1),
    )
    return text


def prepare_language_clip(
    path: Path,
    work: Path,
    *,
    length_s: float = 10,
    cancelled: threading.Event | None = None,
) -> list[tuple[float, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"No file at {path}")
    if length_s <= 0:
        raise ValueError("clip_seconds must be greater than 0")
    wav_path = work / "norm.wav"
    normalize_to_pcm(path, wav_path, max_seconds=120, cancelled=cancelled)
    duration_s = _duration_s(wav_path)
    silences = (
        detect_silences(wav_path)
        if cancelled is None
        else detect_silences(wav_path, cancelled=cancelled)
    )
    start_s, end_s = speech_window(duration_s, silences, length_s=length_s)
    return [(start_s, end_s)]


def prepare_question_span(
    path: Path,
    work: Path,
    start_s: float,
    end_s: float,
    *,
    cancelled: threading.Event | None = None,
) -> list[tuple[float, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"No file at {path}")
    wav_path = work / "norm.wav"
    normalize_to_pcm(path, wav_path, start_s=start_s, end_s=end_s, cancelled=cancelled)
    return [(0.0, _duration_s(wav_path))]


def prepare_pieces(
    path: Path,
    work: Path,
    *,
    speakers: bool,
    hard_max_s: float = HARD_MAX_S,
    cancelled: threading.Event | None = None,
) -> list[tuple[float, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"No file at {path}")
    wav_path = work / "norm.wav"
    normalize_to_pcm(path, wav_path, cancelled=cancelled)
    duration_s = _duration_s(wav_path)
    pieces = _pieces_for(wav_path, duration_s, hard_max_s, speakers, cancelled=cancelled)
    log.info(
        "pieces_planned",
        pieces=len(pieces),
        audio_s=round(duration_s, 3),
        hard_cuts=sum(piece.follows_hard_cut for piece in pieces),
    )
    return [(piece.start_s, piece.end_s) for piece in pieces]


def transcribe_prepared_span(
    source: Path,
    work: Path,
    start_s: float,
    end_s: float,
    *,
    config: Config,
    cancelled: threading.Event,
    style: str = "verbatim",
    prompt: str | None = None,
    system: str | None = None,
    reasoning: bool = False,
    show_reasoning: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> str:
    if cancelled.is_set():
        raise RuntimeError("aborted")
    wav_path = work / "norm.wav"
    _ensure_normalized_wav(source, wav_path, cancelled=cancelled)
    headers: dict[str, str] = {}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    url = f"{config.base_url}/chat/completions"
    label = f"span-{start_s:.3f}-{end_s:.3f}"
    with httpx.Client(transport=transport, timeout=1800.0) as client:
        finished = threading.Event()

        def watch() -> None:
            while not finished.is_set():
                if cancelled.wait(0.2):
                    client.close()
                    return

        threading.Thread(target=watch, daemon=True).start()
        try:
            return _transcribe_span(
                client,
                config,
                url,
                headers,
                wav_path,
                work,
                start_s,
                end_s,
                label,
                can_split=not reasoning,
                style=style,
                prompt=prompt,
                system=system,
                reasoning=reasoning,
                show_reasoning=show_reasoning,
                cancelled=cancelled,
            )
        except Exception:
            if cancelled.is_set():
                raise RuntimeError("aborted") from None
            raise
        finally:
            finished.set()


def media_duration_s(path: Path) -> float:
    if not path.is_file():
        raise FileNotFoundError(f"No file at {path}")
    return _duration_s(path)


def transcribe_file(
    path: Path,
    *,
    config: Config,
    transport: httpx.BaseTransport | None = None,
    hard_max_s: float = HARD_MAX_S,
    speakers: bool = False,
    style: str = "verbatim",
    prompt: str | None = None,
    max_concurrency: int = 1,
) -> str:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    headers: dict[str, str] = {}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    url = f"{config.base_url}/chat/completions"
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        spans = prepare_pieces(path, work, speakers=speakers, hard_max_s=hard_max_s)
        wav_path = work / "norm.wav"
        with httpx.Client(transport=transport, timeout=1800.0) as client:
            if max_concurrency == 1 or len(spans) <= 1:
                parts = [
                    _transcribe_span(
                        client,
                        config,
                        url,
                        headers,
                        wav_path,
                        work,
                        start_s,
                        end_s,
                        f"piece{index}",
                        can_split=True,
                        style=style,
                        prompt=prompt,
                    )
                    for index, (start_s, end_s) in enumerate(spans)
                ]
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(max_concurrency, len(spans))
                ) as executor:
                    futures = [
                        executor.submit(
                            _transcribe_span,
                            client,
                            config,
                            url,
                            headers,
                            wav_path,
                            work,
                            start_s,
                            end_s,
                            f"piece{index}",
                            can_split=True,
                            style=style,
                            prompt=prompt,
                        )
                        for index, (start_s, end_s) in enumerate(spans)
                    ]
                    parts = [future.result() for future in futures]
    return stitch_transcripts(parts)
