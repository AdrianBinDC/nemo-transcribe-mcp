import base64
import io
import json
import subprocess
import threading
import time
import wave
from pathlib import Path

import httpx
import pytest

from nemo_transcribe_mcp.config import Config
from nemo_transcribe_mcp.plan import Silence
from nemo_transcribe_mcp.transcribe import (
    IncompleteTranscript,
    _post_transcript,
    answer_text,
    prepare_language_clip,
    prepare_question_span,
    transcribe_file,
    transcribe_prepared_span,
)

SPARK = Config(
    base_url="http://127.0.0.1:8010/v1",
    model="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4",
    api_key="test-key",
)


def _one_second_wav(path: Path) -> None:
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000)


def test_short_file_returns_the_model_transcript(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    seen: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Hello from the booth."},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    text = transcribe_file(source, config=SPARK, transport=httpx.MockTransport(handler))

    assert text == "Hello from the booth."
    request = seen["request"]
    assert str(request.url) == "http://127.0.0.1:8010/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["model"] == SPARK.model
    assert body["temperature"] == 0
    assert body["top_p"] == 1.0
    assert body["seed"] == 0
    assert body["max_tokens"] == 65011
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["skip_special_tokens"] is False
    assert body["spaces_between_special_tokens"] is False
    assert "mm_processor_kwargs" not in body
    content = body["messages"][0]["content"]
    assert content[0]["text"] == (
        "Audio transcription. Language: as spoken. "
        "Wording: verbatim, including fillers and repetitions. "
        "Formatting: punctuation and capitalization. "
        "Output: transcript only."
    )
    url = content[1]["audio_url"]["url"]
    encoded = url.removeprefix("data:audio/wav;base64,")
    assert encoded != url
    with wave.open(io.BytesIO(base64.b64decode(encoded))) as sent:
        assert sent.getnchannels() == 1
        assert sent.getframerate() == 16000
        assert sent.getsampwidth() == 2
        assert sent.getnframes() == 16000


def test_clean_style_asks_the_model_to_drop_fillers(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    seen: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Hello from the booth."},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    transcribe_file(source, config=SPARK, transport=httpx.MockTransport(handler), style="clean")

    body = json.loads(seen["request"].content)
    assert body["messages"][0]["content"][0]["text"] == (
        "Audio transcription. Language: as spoken. "
        "Wording: omit fillers and accidental repetitions; keep the remaining spoken wording unchanged. "
        "Formatting: punctuation and capitalization. "
        "Output: transcript only."
    )


def test_technical_style_asks_the_model_to_keep_exact_strings(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    seen: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "mail at example.com"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    transcribe_file(source, config=SPARK, transport=httpx.MockTransport(handler), style="technical")

    body = json.loads(seen["request"].content)
    assert body["messages"][0]["content"][0]["text"] == (
        "Transcribe as a clean written transcript. "
        "Preserve exact values and punctuation/separators in emails, URLs, file paths, commands, and identifiers. "
        "Use conventional written forms."
    )


def test_raw_dictation_asks_for_spoken_numbers_and_no_punctuation(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    seen: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "twenty nine"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    transcribe_file(
        source, config=SPARK, transport=httpx.MockTransport(handler), style="raw_dictation"
    )

    body = json.loads(seen["request"].content)
    assert body["messages"][0]["content"][0]["text"] == (
        "Transcribe word for word without punctuation. "
        "Write numbers as spoken words and keep individually spoken letters separate."
    )


def test_a_translation_prompt_is_sent_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    seen: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Bonjour."},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    transcribe_file(
        source,
        config=SPARK,
        transport=httpx.MockTransport(handler),
        prompt="Please translate the given speech to French.",
    )

    body = json.loads(seen["request"].content)
    assert (
        body["messages"][0]["content"][0]["text"] == "Please translate the given speech to French."
    )


def test_a_language_clip_keeps_only_the_first_seconds(tmp_path: Path) -> None:
    longer = tmp_path / "longer.wav"
    with wave.open(str(longer), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 32000)
    work = tmp_path / "work"
    work.mkdir()

    spans = prepare_language_clip(longer, work, length_s=1)

    assert spans[0][0] == 0.0
    assert spans[0][1] == pytest.approx(1.0, abs=0.05)


def test_length_finish_means_the_transcript_was_cut_off(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "partial words"},
                        "finish_reason": "length",
                    }
                ]
            },
        )

    with pytest.raises(IncompleteTranscript, match="cut off") as raised:
        transcribe_file(source, config=SPARK, transport=httpx.MockTransport(handler))
    assert raised.value.text == "partial words"


def _gap_wav(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-filter_complex",
            "[0][1][2]concat=n=3:v=0:a=1",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def test_long_file_is_sent_one_piece_at_a_time(tmp_path: Path) -> None:
    source = tmp_path / "show.wav"
    _gap_wav(source)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        text = "left side" if len(calls) == 1 else "right side"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    text = transcribe_file(
        source,
        config=SPARK,
        transport=httpx.MockTransport(handler),
        hard_max_s=5,
    )

    assert text == "left side\nright side"
    assert len(calls) == 2
    second = json.loads(calls[1].content)
    encoded = second["messages"][0]["content"][1]["audio_url"]["url"].removeprefix(
        "data:audio/wav;base64,"
    )
    with wave.open(io.BytesIO(base64.b64decode(encoded))) as sent:
        # The pause is at about 4.5 s, so the second piece is the tail, not the whole file.
        assert 3 < sent.getnframes() / sent.getframerate() < 4


def test_looser_silence_pass_runs_when_the_first_finds_no_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "show.wav"
    _gap_wav(source)
    seen: list[tuple[float, float]] = []

    def fake_detect(
        path: Path, *, noise_db: float = -35, min_silence_s: float = 0.5
    ) -> list[Silence]:
        del path
        seen.append((noise_db, min_silence_s))
        if len(seen) == 1:
            return []
        return [Silence(4.0, 5.0)]

    monkeypatch.setattr("nemo_transcribe_mcp.transcribe.detect_silences", fake_detect)

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "words"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    transcribe_file(source, config=SPARK, transport=httpx.MockTransport(handler), hard_max_s=5)

    assert seen == [(-35, 0.5), (-30, 0.3)]


def test_speakers_repeat_ten_seconds_at_the_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "talk.wav"
    with wave.open(str(source), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000 * 20)
    monkeypatch.setattr(
        "nemo_transcribe_mcp.transcribe.detect_silences",
        lambda path, **kwargs: [Silence(12.0, 13.0)],
    )
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "words"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    transcribe_file(
        source,
        config=SPARK,
        transport=httpx.MockTransport(handler),
        hard_max_s=14,
        speakers=True,
    )

    encoded = json.loads(calls[1].content)["messages"][0]["content"][1]["audio_url"]["url"]
    encoded = encoded.removeprefix("data:audio/wav;base64,")
    with wave.open(io.BytesIO(base64.b64decode(encoded))) as sent:
        # Cut at 12.5 s, then start 10 s earlier: 2.5 s through 20 s.
        assert 17 < sent.getnframes() / sent.getframerate() < 18


def test_a_cut_off_piece_is_split_and_sent_again(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            text = "partial words"
            finish = "length"
        else:
            text = "left half" if len(calls) == 2 else "right half"
            finish = "stop"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": finish,
                    }
                ]
            },
        )

    text = transcribe_file(source, config=SPARK, transport=httpx.MockTransport(handler))

    assert text == "left half\nright half"
    assert len(calls) == 3


def test_cut_off_split_preserves_system_prompt_and_overlaps_halves(tmp_path: Path) -> None:
    source = tmp_path / "long.wav"
    with wave.open(str(source), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000 * 40)
    work = tmp_path / "work"
    work.mkdir()
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            content = "partial"
            finish = "length"
        elif len(calls) == 2:
            content = "<spk:0> opening words <spk:1> shared overlap phrase"
            finish = "stop"
        else:
            content = "<spk:4> shared overlap phrase continues <spk:5> closing words"
            finish = "stop"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish,
                    }
                ]
            },
        )

    text = transcribe_prepared_span(
        source,
        work,
        0.0,
        40.0,
        config=SPARK,
        cancelled=threading.Event(),
        style="verbatim",
        system="Preserve domain terminology.",
        transport=httpx.MockTransport(handler),
    )

    assert text == (
        "<spk:0> opening words <spk:1> shared overlap phrase continues <spk:2> closing words"
    )
    assert len(calls) == 3
    for request in calls:
        body = json.loads(request.content)
        assert body["messages"][0] == {
            "role": "system",
            "content": "Preserve domain terminology.",
        }

    def sent_duration_s(request: httpx.Request) -> float:
        body = json.loads(request.content)
        encoded = body["messages"][1]["content"][1]["audio_url"]["url"].removeprefix(
            "data:audio/wav;base64,"
        )
        with wave.open(io.BytesIO(base64.b64decode(encoded))) as sent:
            return sent.getnframes() / sent.getframerate()

    # 40 s span splits at 20 s: left is [0, 20] (20 s), right overlaps 10 s -> [10, 40] (30 s).
    assert sent_duration_s(calls[1]) == pytest.approx(20.0, abs=0.1)
    assert sent_duration_s(calls[2]) == pytest.approx(30.0, abs=0.1)


def test_a_question_sends_the_reasoning_preset(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    seen: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "FedEx.",
                            "reasoning_content": "The host says FedEx.",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    text = transcribe_prepared_span(
        source,
        tmp_path,
        0.0,
        1.0,
        config=SPARK,
        cancelled=threading.Event(),
        style="audio_qa",
        prompt="Who is named?",
        system="Answer the question directly.",
        reasoning=True,
        show_reasoning=False,
        transport=httpx.MockTransport(handler),
    )

    assert text == "FedEx."
    body = json.loads(seen["request"].content)
    assert body["temperature"] == 0.6
    assert body["top_p"] == 0.95
    assert body["max_tokens"] == 20480
    assert body["top_k"] == -1
    assert body["thinking_token_budget"] == 17408
    assert body["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_budget": 16384}
    assert body["messages"][0] == {"role": "system", "content": "Answer the question directly."}
    assert body["messages"][1]["content"][0]["text"] == "Who is named?"


def test_show_reasoning_keeps_the_model_reasoning() -> None:
    message = {"content": "FedEx.", "reasoning_content": "The host says FedEx."}
    assert answer_text(message, show_reasoning=False) == "FedEx."
    assert answer_text(message, show_reasoning=True) == "The host says FedEx.\n\nFedEx."


def test_length_cutoff_with_null_content_is_incomplete(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "Still thinking about the clip.",
                        },
                        "finish_reason": "length",
                    }
                ]
            },
        )

    with pytest.raises(IncompleteTranscript, match="cut off") as raised:
        transcribe_prepared_span(
            source,
            tmp_path,
            0.0,
            1.0,
            config=SPARK,
            cancelled=threading.Event(),
            style="audio_qa",
            prompt="What was said?",
            system="Answer directly.",
            reasoning=True,
            transport=httpx.MockTransport(handler),
        )
    assert raised.value.text == "Still thinking about the clip."


def test_null_content_without_cutoff_stays_a_type_error(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": None},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    with pytest.raises(TypeError, match="model content was not text"):
        transcribe_prepared_span(
            source,
            tmp_path,
            0.0,
            1.0,
            config=SPARK,
            cancelled=threading.Event(),
            style="audio_qa",
            prompt="What was said?",
            reasoning=True,
            transport=httpx.MockTransport(handler),
        )


def test_missing_file_names_the_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope.wav"
    with pytest.raises(FileNotFoundError, match="nope.wav"):
        transcribe_file(
            missing,
            config=SPARK,
            transport=httpx.MockTransport(lambda request: httpx.Response(500)),
        )


def test_prepare_question_span_normalizes_only_requested_slice(tmp_path: Path) -> None:
    source = tmp_path / "three_seconds.wav"
    with wave.open(str(source), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000 * 3)
    work = tmp_path / "work"
    work.mkdir()

    spans = prepare_question_span(source, work, 1.0, 2.0)

    assert len(spans) == 1
    assert spans[0][0] == 0.0
    assert spans[0][1] == pytest.approx(1.0, abs=0.05)
    with wave.open(str(work / "norm.wav"), "r") as norm:
        duration_s = norm.getnframes() / norm.getframerate()
        assert duration_s == pytest.approx(1.0, abs=0.05)


def test_transient_http_503_retries_and_succeeds(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "recovered"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    text = transcribe_prepared_span(
        source,
        tmp_path,
        0.0,
        1.0,
        config=SPARK,
        cancelled=threading.Event(),
        transport=httpx.MockTransport(handler),
    )

    assert text == "recovered"
    assert calls == 2


def test_transient_connect_error_retries_and_succeeds(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "back online"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    text = transcribe_prepared_span(
        source,
        tmp_path,
        0.0,
        1.0,
        config=SPARK,
        cancelled=threading.Event(),
        transport=httpx.MockTransport(handler),
    )

    assert text == "back online"
    assert calls == 2


def test_http_400_fails_immediately_without_retrying(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, text="bad request")

    with pytest.raises(httpx.HTTPStatusError):
        transcribe_prepared_span(
            source,
            tmp_path,
            0.0,
            1.0,
            config=SPARK,
            cancelled=threading.Event(),
            transport=httpx.MockTransport(handler),
        )

    assert calls == 1


def test_cancel_aborts_retry_wait_immediately(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    wav = source.read_bytes()
    cancelled = threading.Event()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        threading.Timer(0.05, cancelled.set).start()
        return httpx.Response(503, text="busy")

    started = time.monotonic()
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(RuntimeError, match="aborted"),
    ):
        _post_transcript(
            client,
            SPARK,
            f"{SPARK.base_url}/chat/completions",
            {},
            wav,
            1.0,
            "verbatim",
            cancelled=cancelled,
            max_attempts=3,
            retry_backoff_s=10.0,
        )

    assert time.monotonic() - started < 1.0
    assert calls == 1


def test_concurrent_transcribe_prepared_span_normalizes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nemo_transcribe_mcp import transcribe as transcribe_mod

    source = tmp_path / "two_seconds.wav"
    with wave.open(str(source), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000 * 2)
    work = tmp_path / "work"
    work.mkdir()

    real_normalize = transcribe_mod.normalize_to_pcm
    normalize_calls = 0
    normalize_guard = threading.Lock()

    def counted_normalize(src: Path, dest: Path, **kwargs: object) -> None:
        nonlocal normalize_calls
        with normalize_guard:
            normalize_calls += 1
        time.sleep(0.05)
        real_normalize(src, dest, **kwargs)

    monkeypatch.setattr(transcribe_mod, "normalize_to_pcm", counted_normalize)

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    import concurrent.futures

    def run_span(start_s: float, end_s: float) -> str:
        return transcribe_prepared_span(
            source,
            work,
            start_s,
            end_s,
            config=SPARK,
            cancelled=threading.Event(),
            transport=httpx.MockTransport(handler),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run_span, 0.0, 1.0), executor.submit(run_span, 1.0, 2.0)]
        results = [future.result() for future in futures]

    assert results == ["ok", "ok"]
    assert normalize_calls == 1
    assert transcribe_mod._NORM_LOCKS == {}


def test_transcribe_file_parallel_chunks_preserve_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nemo_transcribe_mcp import transcribe as transcribe_mod

    source = tmp_path / "show.wav"
    _gap_wav(source)
    guard = threading.Lock()
    active = 0
    peak = 0
    two_running = threading.Event()
    real_span = transcribe_mod._transcribe_span

    def concurrent_span(*args: object, **kwargs: object) -> str:
        nonlocal active, peak
        # Measure worker overlap here. httpx.MockTransport can serialize
        # handler entry on a shared Client, which made a peak==2 assert flake.
        with guard:
            active += 1
            peak = max(peak, active)
            if active >= 2:
                two_running.set()
        assert two_running.wait(2.0)
        time.sleep(0.03)
        try:
            return real_span(*args, **kwargs)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(transcribe_mod, "_transcribe_span", concurrent_span)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        encoded = body["messages"][0]["content"][1]["audio_url"]["url"].removeprefix(
            "data:audio/wav;base64,"
        )
        with wave.open(io.BytesIO(base64.b64decode(encoded))) as sent:
            duration_s = sent.getnframes() / sent.getframerate()
        # First planned piece is ~4.5s, second is ~3.5s.
        text = "first piece" if duration_s > 4.0 else "second piece"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    text = transcribe_file(
        source,
        config=SPARK,
        transport=httpx.MockTransport(handler),
        hard_max_s=5,
        max_concurrency=2,
    )

    assert peak == 2
    assert text == "first piece\nsecond piece"


def test_transcribe_file_rejects_non_positive_max_concurrency(tmp_path: Path) -> None:
    source = tmp_path / "note.wav"
    _one_second_wav(source)
    with pytest.raises(ValueError, match="max_concurrency"):
        transcribe_file(
            source,
            config=SPARK,
            transport=httpx.MockTransport(lambda request: httpx.Response(200)),
            max_concurrency=0,
        )
