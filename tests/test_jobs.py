import gc
import hashlib
import json
import sqlite3
import threading
import time
import warnings
from pathlib import Path

import pytest

from nemo_transcribe_mcp.jobs import Jobs, JobStore, _idem_key, run_job


def _audio(tmp_path: Path) -> Path:
    path = tmp_path / "clip.bin"
    path.write_bytes(b"x" * 64)
    return path


def _settings() -> dict[str, object]:
    return {"speakers": 0, "model": "m", "prompts_version": "test"}


def test_a_second_request_reuses_the_job_that_is_already_running(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    first = store.submit(audio, _settings())
    second = store.submit(audio, _settings())
    store.close()

    assert first.id.startswith("j_")
    assert second.id == first.id
    assert second.cached is False


def test_a_finished_job_comes_back_as_cached(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())
    store.finish(job.id, "hello")

    again = store.submit(audio, _settings())
    store.close()

    assert again.id == job.id
    assert again.cached is True


def test_reopening_the_database_queues_an_interrupted_job_and_keeps_its_piece(
    tmp_path: Path,
) -> None:
    db = tmp_path / "jobs.db"
    store = JobStore(db)
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())
    store.mark_running(job.id)
    store.save_chunk(job.id, 0, 0.0, 1.0, "hello")
    store.close()

    reopened = JobStore(db)
    loaded = reopened.get(job.id)
    chunks = reopened.chunks(job.id)
    reopened.close()

    assert loaded.state == "queued"
    assert chunks[0].text == "hello"


def test_resume_does_not_send_a_piece_that_was_already_stored(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())
    store.save_chunk(job.id, 0, 0.0, 1.0, "hello")
    seen: list[float] = []

    def piece(start: float, end: float, cancelled: threading.Event, work: Path) -> str:
        seen.append(start)
        return "there"

    text = run_job(store, job.id, [(0.0, 1.0), (1.0, 2.0)], piece, tmp_path)
    state = store.get(job.id).state
    store.close()

    assert seen == [1.0]
    assert text == "hello\nthere"
    assert state == "done"


def test_cancel_leaves_the_finished_piece_readable(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())
    store.save_chunk(job.id, 0, 0.0, 1.0, "kept")
    store.request_cancel(job.id)
    seen: list[float] = []

    def piece(start: float, end: float, cancelled: threading.Event, work: Path) -> str:
        seen.append(start)
        return "nope"

    text = run_job(store, job.id, [(0.0, 1.0), (1.0, 2.0)], piece, tmp_path)
    state = store.get(job.id).state
    store.close()

    assert seen == []
    assert text == "kept"
    assert state == "cancelled"


def test_cancel_stops_the_piece_that_is_in_flight(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())
    entered = threading.Event()

    def piece(start: float, end: float, cancelled: threading.Event, work: Path) -> str:
        entered.set()
        if cancelled.wait(2):
            raise RuntimeError("aborted")
        return "done"

    worker = threading.Thread(
        target=lambda: run_job(store, job.id, [(0.0, 1.0)], piece, tmp_path),
    )
    worker.start()
    assert entered.wait(1)
    store.request_cancel(job.id)
    worker.join(2)
    state = store.get(job.id).state
    store.close()

    assert not worker.is_alive()
    assert state == "cancelled"


def test_a_fast_transcription_returns_the_words(tmp_path: Path) -> None:
    audio = _audio(tmp_path)

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        return [(0.0, 1.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        return "hello"

    jobs = Jobs(tmp_path / "jobs.db", plan=plan, transcribe_piece=piece)
    result = jobs.transcribe(audio, _settings(), wait_seconds=2)
    jobs.close()

    assert result == "hello"


def test_a_slow_transcription_returns_a_job_id(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    hold = threading.Event()

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        return [(0.0, 1.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        hold.wait(2)
        return "later"

    jobs = Jobs(tmp_path / "jobs.db", plan=plan, transcribe_piece=piece)
    result = jobs.transcribe(audio, _settings(), wait_seconds=0)
    hold.set()
    jobs.close()

    assert isinstance(result, dict)
    assert result["job_id"].startswith("j_")
    assert result["state"] in {"queued", "running"}
    assert "get_job_status" in result["message_for_agent"]


def test_status_waits_until_the_job_finishes(tmp_path: Path) -> None:
    audio = _audio(tmp_path)

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        return [(0.0, 1.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        time.sleep(0.2)
        return "hello"

    jobs = Jobs(tmp_path / "jobs.db", plan=plan, transcribe_piece=piece)
    started = jobs.transcribe(audio, _settings(), wait_seconds=0)
    assert isinstance(started, dict)
    status = jobs.status(started["job_id"], wait_seconds=2)
    text = jobs.result(started["job_id"])
    jobs.close()

    assert status["state"] == "done"
    assert status["progress"]["chunks_done"] == 1
    assert text == "hello"


def test_result_can_return_a_slice(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())
    store.finish(job.id, "abcdefghij")
    store.close()
    jobs = Jobs(tmp_path / "jobs.db", plan=lambda *_: [], transcribe_piece=lambda *_: "")

    assert jobs.result(job.id, offset=2, limit=3) == "cde"
    jobs.close()


def test_list_includes_the_job(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    jobs = Jobs(
        tmp_path / "jobs.db",
        plan=lambda path, settings, work: [(0.0, 1.0)],
        transcribe_piece=lambda path, settings, start, end, cancelled, work: "hello",
    )
    jobs.transcribe(audio, _settings(), wait_seconds=2)
    listed = jobs.list()
    jobs.close()

    assert listed[0]["state"] == "done"
    assert listed[0]["source"]["kind"] == "file"


def test_a_finished_file_is_returned_with_cached_set(tmp_path: Path) -> None:
    audio = _audio(tmp_path)

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        return [(0.0, 1.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        return "hello"

    jobs = Jobs(tmp_path / "jobs.db", plan=plan, transcribe_piece=piece)
    jobs.transcribe(audio, _settings(), wait_seconds=2)
    again = jobs.transcribe(audio, _settings(), wait_seconds=2)
    jobs.close()

    assert isinstance(again, dict)
    assert again["cached"] is True
    assert again["state"] == "done"


def test_a_second_file_waits_until_the_first_finishes(tmp_path: Path) -> None:
    first = tmp_path / "a.bin"
    second = tmp_path / "b.bin"
    first.write_bytes(b"a" * 64)
    second.write_bytes(b"b" * 64)
    started = threading.Event()
    release = threading.Event()
    seen: list[str] = []

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        seen.append(path.name)
        if path.name == "a.bin":
            started.set()
            release.wait(2)
        return path.name

    jobs = Jobs(
        tmp_path / "jobs.db",
        plan=lambda path, settings, work: [(0.0, 1.0)],
        transcribe_piece=piece,
    )
    jobs.transcribe(first, _settings(), wait_seconds=0)
    assert started.wait(1)
    waiting = jobs.transcribe(second, _settings(), wait_seconds=0)
    assert isinstance(waiting, dict)
    assert waiting["state"] == "queued"
    assert "waiting" in waiting["message_for_agent"].lower()
    assert seen == ["a.bin"]

    release.set()
    status = jobs.status(waiting["job_id"], wait_seconds=2)
    text = jobs.result(waiting["job_id"])
    jobs.close()

    assert status["state"] == "done"
    assert seen == ["a.bin", "b.bin"]
    assert text == "b.bin"


def test_unknown_job_is_rejected(tmp_path: Path) -> None:
    jobs = Jobs(tmp_path / "jobs.db", plan=lambda *_: [], transcribe_piece=lambda *_: "")
    with pytest.raises(KeyError, match="missing"):
        jobs.status("missing")
    jobs.close()


def _legacy_idem_key(data: bytes, settings: dict[str, object]) -> str:
    window = 1024 * 1024
    first = data[:window]
    last = data[-window:] if data else b""
    source = hashlib.sha256(f"{len(data)}:".encode() + first + b":" + last).hexdigest()
    body = json.dumps(
        {"settings": settings, "source": source}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(body.encode()).hexdigest()


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"small-audio-bytes",
        b"a" * (1024 * 1024),
        b"a" * (1024 * 1024) + b"tail-extra-123",
        b"h" * (1024 * 1024) + b"m" * 4096 + b"t" * (1024 * 1024),
    ],
)
def test_idem_key_matches_legacy_hash_without_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> None:
    audio = tmp_path / "sample.bin"
    audio.write_bytes(payload)
    expected = _legacy_idem_key(payload, _settings())

    def forbid_read_bytes(self: Path) -> bytes:
        raise AssertionError("read_bytes must not be called")

    monkeypatch.setattr(Path, "read_bytes", forbid_read_bytes)

    assert _idem_key(audio, _settings()) == expected


def test_idem_key_streams_head_and_tail_of_large_sparse_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = 1024 * 1024
    total_size = 64 * 1024 * 1024
    head = b"H" * 16 + b"\x00" * (window - 16)
    tail = b"\x00" * (window - 16) + b"T" * 16
    audio = tmp_path / "huge.wav"
    with audio.open("wb") as handle:
        handle.write(b"H" * 16)
        handle.seek(total_size - 16)
        handle.write(b"T" * 16)

    def forbid_read_bytes(self: Path) -> bytes:
        raise AssertionError("read_bytes must not be called")

    monkeypatch.setattr(Path, "read_bytes", forbid_read_bytes)

    source = hashlib.sha256(f"{total_size}:".encode() + head + b":" + tail).hexdigest()
    body = json.dumps(
        {"settings": _settings(), "source": source}, sort_keys=True, separators=(",", ":")
    )
    expected = hashlib.sha256(body.encode()).hexdigest()

    assert _idem_key(audio, _settings()) == expected


def test_job_temp_dir_is_cleaned_up_under_work_root_on_success(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    work_root = tmp_path / "work"
    seen_folders: list[Path] = []

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        seen_folders.append(work)
        (work / "norm.wav").write_bytes(b"wav")
        return [(0.0, 1.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        (work / "span-0.wav").write_bytes(b"span")
        return "done"

    jobs = Jobs(
        work_root / "jobs.db",
        plan=plan,
        transcribe_piece=piece,
        work_root=work_root,
    )
    result = jobs.transcribe(audio, _settings(), wait_seconds=2)
    jobs.close()

    assert result == "done"
    assert len(seen_folders) == 1
    assert seen_folders[0].parent == work_root / "tmp"
    assert not seen_folders[0].exists()


def test_job_temp_dir_is_cleaned_up_on_failure(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    work_root = tmp_path / "work"
    seen_folders: list[Path] = []

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        seen_folders.append(work)
        (work / "norm.wav").write_bytes(b"wav")
        raise RuntimeError("boom")

    jobs = Jobs(
        work_root / "jobs.db",
        plan=plan,
        transcribe_piece=lambda *_: "nope",
        work_root=work_root,
    )
    outcome = jobs.transcribe(audio, _settings(), wait_seconds=2)
    jobs.close()

    assert isinstance(outcome, dict)
    assert outcome["state"] == "failed"
    assert len(seen_folders) == 1
    assert not seen_folders[0].exists()


def test_job_temp_dir_is_cleaned_up_on_cancellation(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    work_root = tmp_path / "work"
    entered = threading.Event()
    seen_folders: list[Path] = []

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        seen_folders.append(work)
        (work / "norm.wav").write_bytes(b"wav")
        return [(0.0, 1.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        (work / "span-0.wav").write_bytes(b"span")
        entered.set()
        if cancelled.wait(2):
            raise RuntimeError("aborted")
        return "nope"

    jobs = Jobs(
        work_root / "jobs.db",
        plan=plan,
        transcribe_piece=piece,
        work_root=work_root,
    )
    started = jobs.transcribe(audio, _settings(), wait_seconds=0)
    assert isinstance(started, dict)
    assert entered.wait(1)
    jobs.cancel(started["job_id"])
    status = jobs.status(started["job_id"], wait_seconds=2)
    jobs.close()

    assert status["state"] == "cancelled"
    assert len(seen_folders) == 1
    assert not seen_folders[0].exists()


def test_jobs_close_closes_sqlite_connection_idempotently(tmp_path: Path) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        jobs = Jobs(
            tmp_path / "jobs.db",
            plan=lambda *_: [],
            transcribe_piece=lambda *_: "",
        )
        jobs.close()
        jobs.close()
        with pytest.raises(sqlite3.ProgrammingError):
            jobs.list()
        del jobs
        gc.collect()

    unclosed = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert unclosed == []


def test_settings_json_migrates_legacy_db_and_skips_null_rows(tmp_path: Path) -> None:
    db = tmp_path / "jobs.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            idem_key TEXT NOT NULL,
            state TEXT NOT NULL,
            source_path TEXT NOT NULL,
            result_text TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0
        );
        INSERT INTO jobs (id, idem_key, state, source_path)
        VALUES ('j_legacy', 'k_legacy', 'queued', '/tmp/legacy.wav');
        """
    )
    conn.commit()
    conn.close()

    store = JobStore(db)
    assert store.queued_jobs() == []

    audio = _audio(tmp_path)
    settings = {"speakers": 2, "style": "clean", "model": "m", "prompts_version": "v1"}
    job = store.submit(audio, settings)
    queued = store.queued_jobs()
    store.close()

    assert queued == [(job.id, audio, settings)]


def test_resume_queued_resumes_interrupted_jobs_with_preserved_chunks(tmp_path: Path) -> None:
    db = tmp_path / "jobs.db"
    audio = _audio(tmp_path)
    settings = {"speakers": 0, "style": "verbatim", "model": "m", "prompts_version": "v1"}

    store = JobStore(db)
    job = store.submit(audio, settings)
    store.mark_running(job.id)
    store.save_chunk(job.id, 0, 0.0, 1.0, "chunk zero")
    store.close()

    seen_settings: list[dict[str, object]] = []
    seen_starts: list[float] = []

    def plan(
        path: Path,
        job_settings: dict[str, object],
        work: Path,
        cancelled: threading.Event,
    ) -> list[tuple[float, float]]:
        seen_settings.append(dict(job_settings))
        return [(0.0, 1.0), (1.0, 2.0)]

    def piece(
        path: Path,
        job_settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        seen_starts.append(start)
        return "chunk one"

    jobs = Jobs(db, plan=plan, transcribe_piece=piece)
    assert jobs.resume_queued() == 1
    status = jobs.status(job.id, wait_seconds=2)
    text = jobs.result(job.id)
    jobs.close()

    assert status["state"] == "done"
    assert seen_settings == [settings]
    assert seen_starts == [1.0]
    assert text == "chunk zero\nchunk one"


def test_cancel_during_prepare_marks_job_cancelled(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    entered = threading.Event()
    plan_called = threading.Event()

    def prepare(
        path: Path,
        settings: dict[str, object],
        work: Path,
        cancelled: threading.Event,
    ) -> None:
        entered.set()
        if cancelled.wait(2):
            raise RuntimeError("aborted")

    def plan(
        path: Path,
        settings: dict[str, object],
        work: Path,
        cancelled: threading.Event,
    ) -> list[tuple[float, float]]:
        plan_called.set()
        return [(0.0, 1.0)]

    jobs = Jobs(
        tmp_path / "jobs.db",
        plan=plan,
        transcribe_piece=lambda *_: "nope",
        prepare=prepare,
    )
    started = jobs.transcribe(audio, _settings(), wait_seconds=0)
    assert isinstance(started, dict)
    assert entered.wait(1)
    jobs.cancel(started["job_id"])
    status = jobs.status(started["job_id"], wait_seconds=2)
    jobs.close()

    assert status["state"] == "cancelled"
    assert not plan_called.is_set()


def test_cancel_during_plan_marks_job_cancelled_and_preserves_chunks(tmp_path: Path) -> None:
    db = tmp_path / "jobs.db"
    audio = _audio(tmp_path)
    store = JobStore(db)
    job = store.submit(audio, _settings())
    store.save_chunk(job.id, 0, 0.0, 1.0, "kept chunk")
    store.close()

    entered = threading.Event()

    def plan(
        path: Path,
        settings: dict[str, object],
        work: Path,
        cancelled: threading.Event,
    ) -> list[tuple[float, float]]:
        entered.set()
        cancelled.wait(2)
        return [(0.0, 1.0), (1.0, 2.0)]

    jobs = Jobs(db, plan=plan, transcribe_piece=lambda *_: "nope")
    assert jobs.resume_queued() == 1
    assert entered.wait(1)
    jobs.cancel(job.id)
    status = jobs.status(job.id, wait_seconds=2)
    text = jobs.result(job.id)
    jobs.close()

    assert status["state"] == "cancelled"
    assert text == "kept chunk"


def test_status_reports_chunks_total_and_total_chars(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    second_started = threading.Event()
    release_second = threading.Event()

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        return [(0.0, 1.0), (1.0, 2.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        if start == 1.0:
            second_started.set()
            release_second.wait(2)
            return "world"
        return "hello"

    jobs = Jobs(tmp_path / "jobs.db", plan=plan, transcribe_piece=piece)
    started = jobs.transcribe(audio, _settings(), wait_seconds=0)
    assert isinstance(started, dict)
    assert second_started.wait(1)
    mid = jobs.status(started["job_id"])
    assert mid["progress"] == {"chunks_done": 1, "chunks_total": 2}
    assert "total_chars" not in mid

    release_second.set()
    done = jobs.status(started["job_id"], wait_seconds=2)
    jobs.close()

    assert done["state"] == "done"
    assert done["progress"] == {"chunks_done": 2, "chunks_total": 2}
    assert done["total_chars"] == len("hello\nworld")


def test_cached_hit_inlines_short_text_and_points_large_text_to_get_job_result(
    tmp_path: Path,
) -> None:
    short_audio = tmp_path / "short.bin"
    short_audio.write_bytes(b"s" * 64)
    long_audio = tmp_path / "long.bin"
    long_audio.write_bytes(b"l" * 64)
    big_text = "x" * 9000

    jobs = Jobs(
        tmp_path / "jobs.db",
        plan=lambda *_: [(0.0, 1.0)],
        transcribe_piece=lambda path, *_: "en_us" if path.name == "short.bin" else big_text,
    )
    assert jobs.transcribe(short_audio, _settings(), wait_seconds=2) == "en_us"
    short_cached = jobs.transcribe(short_audio, _settings(), wait_seconds=2)
    assert isinstance(short_cached, dict)
    assert short_cached["cached"] is True
    assert short_cached["text"] == "en_us"
    assert short_cached["total_chars"] == 5

    assert jobs.transcribe(long_audio, _settings(), wait_seconds=2) == big_text
    long_cached = jobs.transcribe(long_audio, _settings(), wait_seconds=2)
    jobs.close()

    assert isinstance(long_cached, dict)
    assert long_cached["cached"] is True
    assert "text" not in long_cached
    assert long_cached["total_chars"] == 9000
    assert "get_job_result" in str(long_cached["message_for_agent"])


def test_result_page_returns_pagination_metadata_and_validates_bounds(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())
    store.finish(job.id, "abcdefghij")
    store.close()
    jobs = Jobs(tmp_path / "jobs.db", plan=lambda *_: [], transcribe_piece=lambda *_: "")

    first = jobs.result_page(job.id, offset=0, limit=4)
    assert first == {
        "text": "abcd",
        "offset": 0,
        "returned": 4,
        "total_chars": 10,
        "has_more": True,
        "next_offset": 4,
    }
    last = jobs.result_page(job.id, offset=8, limit=4)
    assert last == {
        "text": "ij",
        "offset": 8,
        "returned": 2,
        "total_chars": 10,
        "has_more": False,
        "next_offset": None,
    }
    with pytest.raises(ValueError, match="offset"):
        jobs.result_page(job.id, offset=-1, limit=4)
    with pytest.raises(ValueError, match="limit"):
        jobs.result_page(job.id, offset=0, limit=0)
    jobs.close()


def test_list_jobs_filters_in_sql_records_youtube_source_and_validates_args(
    tmp_path: Path,
) -> None:
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    c = tmp_path / "c.bin"
    a.write_bytes(b"a" * 32)
    b.write_bytes(b"b" * 32)
    c.write_bytes(b"c" * 32)

    store = JobStore(tmp_path / "jobs.db")
    j1 = store.submit(a, _settings(), source_kind="file", source_ref=str(a))
    store.finish(j1.id, "one")
    j2 = store.submit(
        b,
        _settings(),
        source_kind="youtube",
        source_ref="https://www.youtube.com/watch?v=abcdefghijk",
    )
    store.fail(j2.id, "boom")
    j3 = store.submit(c, _settings())
    store.finish(j3.id, "three")

    done_only = store.list_jobs(state="done", limit=1)
    assert len(done_only) == 1
    assert done_only[0]["job_id"] == j3.id
    assert done_only[0]["source"] == {"kind": "file", "path": str(c)}

    failed_only = store.list_jobs(state="failed", limit=10)
    assert len(failed_only) == 1
    assert failed_only[0]["job_id"] == j2.id
    assert failed_only[0]["source"] == {
        "kind": "youtube",
        "url": "https://www.youtube.com/watch?v=abcdefghijk",
    }

    with pytest.raises(ValueError, match="limit"):
        store.list_jobs(limit=0)
    with pytest.raises(ValueError, match="state"):
        store.list_jobs(state="bogus")
    store.close()


def test_legacy_db_migrates_chunks_total_and_source_columns(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            idem_key TEXT NOT NULL,
            state TEXT NOT NULL,
            source_path TEXT NOT NULL,
            result_text TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE chunks (
            job_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            start_s REAL NOT NULL,
            end_s REAL NOT NULL,
            text TEXT NOT NULL,
            PRIMARY KEY (job_id, idx)
        );
        """
    )
    conn.execute(
        "INSERT INTO jobs (id, idem_key, state, source_path, result_text) "
        "VALUES ('j_old', 'k1', 'done', '/tmp/old.wav', 'legacy words')"
    )
    conn.commit()
    conn.close()

    store = JobStore(db)
    assert store.chunks_total("j_old") is None
    listed = store.list_jobs()
    assert listed == [
        {"job_id": "j_old", "state": "done", "source": {"kind": "file", "path": "/tmp/old.wav"}}
    ]
    store.close()


def test_parallel_chunks_stitch_in_chronological_order_with_speakers(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())
    second_done = threading.Event()
    completion_order: list[float] = []

    def piece(start: float, end: float, cancelled: threading.Event, work: Path) -> str:
        if start == 0.0:
            # Wait so chunk 1 completes and saves before chunk 0.
            assert second_done.wait(2)
            completion_order.append(start)
            return "<spk:0> opening words <spk:1> shared overlap phrase"
        completion_order.append(start)
        second_done.set()
        return "<spk:4> shared overlap phrase continues <spk:5> closing words"

    text = run_job(
        store,
        job.id,
        [(0.0, 20.0), (10.0, 40.0)],
        piece,
        tmp_path,
        max_concurrency=2,
    )
    state = store.get(job.id).state
    store.close()

    assert state == "done"
    assert completion_order == [10.0, 0.0]
    assert text == (
        "<spk:0> opening words <spk:1> shared overlap phrase continues <spk:2> closing words"
    )


def test_resume_skips_non_contiguous_saved_chunk_indices(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())
    # Chunk 1 finished before an interruption; chunks 0 and 2 did not.
    store.save_chunk(job.id, 1, 1.0, 2.0, "middle")
    assert store.completed_chunk_indices(job.id) == {1}

    seen: list[float] = []
    seen_lock = threading.Lock()

    def piece(start: float, end: float, cancelled: threading.Event, work: Path) -> str:
        with seen_lock:
            seen.append(start)
        return "first" if start == 0.0 else "last"

    text = run_job(
        store,
        job.id,
        [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)],
        piece,
        tmp_path,
        max_concurrency=2,
    )
    state = store.get(job.id).state
    store.close()

    assert sorted(seen) == [0.0, 2.0]
    assert text == "first\nmiddle\nlast"
    assert state == "done"


def test_max_concurrency_caps_parallel_chunks_within_a_job(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    audio = _audio(tmp_path)
    job = store.submit(audio, _settings())

    active = 0
    peak = 0
    guard = threading.Lock()
    two_running = threading.Event()

    def piece(start: float, end: float, cancelled: threading.Event, work: Path) -> str:
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
            if active == 2:
                two_running.set()
        two_running.wait(0.2)
        time.sleep(0.03)
        with guard:
            active -= 1
        return f"chunk-{int(start)}"

    spans = [(float(i), float(i + 1)) for i in range(6)]
    text = run_job(store, job.id, spans, piece, tmp_path, max_concurrency=2)
    store.close()

    assert peak == 2
    assert text == "\n".join(f"chunk-{i}" for i in range(6))


def test_max_concurrency_caps_requests_across_multiple_jobs_and_prepare(tmp_path: Path) -> None:
    files = []
    for idx in range(3):
        path = tmp_path / f"clip{idx}.bin"
        path.write_bytes(bytes([idx + 1]) * 64)
        files.append(path)

    active = 0
    peak = 0
    prepare_calls = 0
    piece_calls = 0
    guard = threading.Lock()
    saw_two = threading.Event()

    def track(duration: float = 0.04) -> None:
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
            if active == 2:
                saw_two.set()
        saw_two.wait(0.3)
        time.sleep(duration)
        with guard:
            active -= 1

    def prepare(
        path: Path,
        settings: dict[str, object],
        work: Path,
        cancelled: threading.Event,
    ) -> None:
        nonlocal prepare_calls
        with guard:
            prepare_calls += 1
        track()

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        return [(0.0, 1.0), (1.0, 2.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        nonlocal piece_calls
        with guard:
            piece_calls += 1
        track()
        return f"{path.stem}-{int(start)}"

    jobs = Jobs(
        tmp_path / "jobs.db",
        plan=plan,
        transcribe_piece=piece,
        prepare=prepare,
        max_concurrency=2,
    )
    started = [jobs.transcribe(path, _settings(), wait_seconds=0) for path in files]
    job_ids = [item["job_id"] for item in started if isinstance(item, dict)]
    assert len(job_ids) == 3

    statuses = [jobs.status(job_id, wait_seconds=5) for job_id in job_ids]
    results = [jobs.result(job_id) for job_id in job_ids]
    jobs.close()

    assert all(status["state"] == "done" for status in statuses)
    assert peak == 2
    assert prepare_calls == 3
    assert piece_calls == 6
    assert results == [
        "clip0-0\nclip0-1",
        "clip1-0\nclip1-1",
        "clip2-0\nclip2-1",
    ]


def test_cancel_mid_batch_aborts_siblings_and_preserves_saved_chunks(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    chunk0_done = threading.Event()
    chunk1_entered = threading.Event()
    chunk1_aborted = threading.Event()
    started_chunks: list[float] = []
    guard = threading.Lock()

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        return [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        with guard:
            started_chunks.append(start)
        if start == 0.0:
            return "saved zero"
        if start == 1.0:
            chunk1_entered.set()
            if cancelled.wait(3):
                chunk1_aborted.set()
                raise RuntimeError("aborted")
            return "should not finish"
        if start == 2.0:
            # Chunk 0 finished so worker picked up chunk 2.
            chunk0_done.set()
            if cancelled.wait(3):
                raise RuntimeError("aborted")
            return "should not finish"
        return "never"

    jobs = Jobs(tmp_path / "jobs.db", plan=plan, transcribe_piece=piece, max_concurrency=2)
    started = jobs.transcribe(audio, _settings(), wait_seconds=0)
    assert isinstance(started, dict)
    assert chunk0_done.wait(2)
    assert chunk1_entered.wait(2)

    jobs.cancel(started["job_id"])
    status = jobs.status(started["job_id"], wait_seconds=3)
    text = jobs.result(started["job_id"])
    jobs.close()

    assert status["state"] == "cancelled"
    assert chunk1_aborted.is_set()
    assert 3.0 not in started_chunks
    assert text == "saved zero"


def test_chunk_failure_aborts_siblings_and_preserves_completed_chunks(tmp_path: Path) -> None:
    db = tmp_path / "jobs.db"
    audio = _audio(tmp_path)
    chunk0_saved = threading.Event()
    sibling_entered = threading.Event()
    sibling_aborted = threading.Event()
    started_chunks: list[float] = []
    guard = threading.Lock()

    def plan(path: Path, settings: dict[str, object], work: Path) -> list[tuple[float, float]]:
        return [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]

    def piece(
        path: Path,
        settings: dict[str, object],
        start: float,
        end: float,
        cancelled: threading.Event,
        work: Path,
    ) -> str:
        with guard:
            started_chunks.append(start)
        if start == 0.0:
            return "kept zero"
        if start == 1.0:
            sibling_entered.set()
            if cancelled.wait(3):
                sibling_aborted.set()
                raise RuntimeError("aborted")
            return "too late"
        if start == 2.0:
            # Chunk 0 has completed and been saved before worker started chunk 2.
            chunk0_saved.set()
            assert sibling_entered.wait(2)
            raise RuntimeError("upstream 500")
        return "never"

    jobs = Jobs(db, plan=plan, transcribe_piece=piece, max_concurrency=2)
    started = jobs.transcribe(audio, _settings(), wait_seconds=0)
    assert isinstance(started, dict)
    status = jobs.status(started["job_id"], wait_seconds=3)
    error_text = jobs.result(started["job_id"])
    jobs.close()

    assert status["state"] == "failed"
    assert "upstream 500" in error_text
    assert chunk0_saved.is_set()
    assert sibling_aborted.is_set()
    assert 3.0 not in started_chunks

    store = JobStore(db)
    assert store.completed_chunk_indices(started["job_id"]) == {0}
    assert [chunk.text for chunk in store.chunks(started["job_id"])] == ["kept zero"]
    store.close()


def test_jobs_and_run_job_reject_non_positive_max_concurrency(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_concurrency"):
        Jobs(
            tmp_path / "jobs.db",
            plan=lambda *_: [],
            transcribe_piece=lambda *_: "",
            max_concurrency=0,
        )

    store = JobStore(tmp_path / "jobs2.db")
    job = store.submit(_audio(tmp_path), _settings())
    with pytest.raises(ValueError, match="max_concurrency"):
        run_job(store, job.id, [], lambda *_: "", tmp_path, max_concurrency=0)
    store.close()
