import concurrent.futures
import contextlib
import hashlib
import inspect
import json
import secrets
import shutil
import sqlite3
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from nemo_transcribe_mcp.plan import stitch_transcripts


@dataclass(frozen=True)
class Job:
    id: str
    cached: bool
    state: str


@dataclass(frozen=True)
class Chunk:
    text: str


_ACTIVE = ("queued", "running", "done")
_JOB_STATES = {"queued", "running", "done", "cancelled", "failed"}
_INLINE_CACHED_CHARS = 8000


def _idem_key(path: Path, settings: dict[str, object]) -> str:
    window = 1024 * 1024
    size = path.stat().st_size
    with path.open("rb") as handle:
        first = handle.read(window)
        if size <= window:
            last = first
        else:
            handle.seek(size - window)
            last = handle.read(window)
    digest = hashlib.sha256()
    digest.update(f"{size}:".encode())
    digest.update(first)
    digest.update(b":")
    digest.update(last)
    source = digest.hexdigest()
    body = json.dumps(
        {"settings": settings, "source": source}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(body.encode()).hexdigest()


class JobStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._events: dict[str, threading.Event] = {}
        self._done: dict[str, threading.Event] = {}
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                idem_key TEXT NOT NULL,
                state TEXT NOT NULL,
                source_path TEXT NOT NULL,
                result_text TEXT,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                settings_json TEXT,
                chunks_total INTEGER,
                source_kind TEXT NOT NULL DEFAULT 'file',
                source_ref TEXT
            );
            CREATE TABLE IF NOT EXISTS chunks (
                job_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                start_s REAL NOT NULL,
                end_s REAL NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (job_id, idx)
            );
            """
        )
        columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(jobs)").fetchall()}
        migrations = (
            ("settings_json", "TEXT"),
            ("chunks_total", "INTEGER"),
            ("source_kind", "TEXT NOT NULL DEFAULT 'file'"),
            ("source_ref", "TEXT"),
        )
        for col_name, col_type in migrations:
            if col_name not in columns:
                self._conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_type}")
        self._conn.execute("UPDATE jobs SET state = 'queued' WHERE state = 'running'")
        self._conn.commit()

    def submit(
        self,
        audio: Path,
        settings: dict[str, object],
        *,
        source_kind: str = "file",
        source_ref: str | None = None,
    ) -> Job:
        key = _idem_key(audio, settings)
        ref = source_ref if source_ref is not None else str(audio)
        with self._lock:
            row = self._conn.execute(
                "SELECT id, state FROM jobs WHERE idem_key = ? AND state IN (?, ?, ?)",
                (key, *_ACTIVE),
            ).fetchone()
            if row is not None:
                return Job(row["id"], cached=row["state"] == "done", state=row["state"])
            job_id = "j_" + secrets.token_hex(16)
            self._conn.execute(
                "INSERT INTO jobs (id, idem_key, state, source_path, settings_json, source_kind, source_ref) "
                "VALUES (?, ?, 'queued', ?, ?, ?, ?)",
                (
                    job_id,
                    key,
                    str(audio),
                    json.dumps(settings, sort_keys=True),
                    source_kind,
                    ref,
                ),
            )
            self._conn.commit()
            self._done.setdefault(job_id, threading.Event())
            return Job(job_id, cached=False, state="queued")

    def get(self, job_id: str) -> Job:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, state FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError("missing")
        return Job(row["id"], cached=row["state"] == "done", state=row["state"])

    def finish(self, job_id: str, text: str) -> None:
        self._set_result(job_id, "done", text)

    def mark_running(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE jobs SET state = 'running' WHERE id = ?", (job_id,))
            self._conn.commit()

    def set_chunks_total(self, job_id: str, total: int) -> None:
        with self._lock:
            self._conn.execute("UPDATE jobs SET chunks_total = ? WHERE id = ?", (total, job_id))
            self._conn.commit()

    def chunks_total(self, job_id: str) -> int | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT chunks_total FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError("missing")
        return row["chunks_total"]

    def mark_cancelled(self, job_id: str, text: str) -> None:
        self._set_result(job_id, "cancelled", text)

    def fail(self, job_id: str, text: str) -> None:
        self._set_result(job_id, "failed", text)

    def save_chunk(self, job_id: str, idx: int, start_s: float, end_s: float, text: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO chunks (job_id, idx, start_s, end_s, text)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(job_id, idx) DO UPDATE SET text = excluded.text
                """,
                (job_id, idx, start_s, end_s, text),
            )
            self._conn.commit()

    def chunks(self, job_id: str) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT text FROM chunks WHERE job_id = ? ORDER BY idx",
                (job_id,),
            ).fetchall()
        return [Chunk(row["text"]) for row in rows]

    def completed_chunk_indices(self, job_id: str) -> set[int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT idx FROM chunks WHERE job_id = ?",
                (job_id,),
            ).fetchall()
        return {int(row["idx"]) for row in rows}

    def result_text(self, job_id: str) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT result_text FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError("missing")
        return row["result_text"] or ""

    def request_cancel(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job_id,))
            self._conn.commit()
            event = self._events.get(job_id)
        if event is not None:
            event.set()

    def bind_cancel(self, job_id: str) -> threading.Event:
        with self._lock:
            event = threading.Event()
            row = self._conn.execute(
                "SELECT cancel_requested FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if row is not None and row["cancel_requested"]:
                event.set()
            self._events[job_id] = event
            return event

    def unbind_cancel(self, job_id: str) -> None:
        with self._lock:
            self._events.pop(job_id, None)

    def wait_until_settled(self, job_id: str, seconds: float) -> bool:
        if self.get(job_id).state in {"done", "cancelled", "failed"}:
            return True
        with self._lock:
            event = self._done.setdefault(job_id, threading.Event())
        if self.get(job_id).state in {"done", "cancelled", "failed"}:
            return True
        return event.wait(seconds)

    def list_jobs(self, *, state: str = "", limit: int = 20) -> list[dict[str, object]]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if state and state not in _JOB_STATES:
            raise ValueError("state must be queued, running, done, cancelled, or failed")
        with self._lock:
            if state:
                rows = self._conn.execute(
                    "SELECT id, state, source_path, source_kind, source_ref "
                    "FROM jobs WHERE state = ? ORDER BY rowid DESC LIMIT ?",
                    (state, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, state, source_path, source_kind, source_ref "
                    "FROM jobs ORDER BY rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        items: list[dict[str, object]] = []
        for row in rows:
            kind = row["source_kind"] or "file"
            ref = row["source_ref"] or row["source_path"]
            source = (
                {"kind": "youtube", "url": ref}
                if kind == "youtube"
                else {"kind": "file", "path": ref}
            )
            items.append(
                {
                    "job_id": row["id"],
                    "state": row["state"],
                    "source": source,
                }
            )
        return items

    def queued_jobs(self) -> list[tuple[str, Path, dict[str, object]]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, source_path, settings_json FROM jobs "
                "WHERE state = 'queued' AND settings_json IS NOT NULL "
                "ORDER BY rowid ASC"
            ).fetchall()
        found: list[tuple[str, Path, dict[str, object]]] = []
        for row in rows:
            try:
                settings = json.loads(row["settings_json"])
            except json.JSONDecodeError:
                continue
            if not isinstance(settings, dict):
                continue
            found.append((row["id"], Path(row["source_path"]), settings))
        return found

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def _set_result(self, job_id: str, state: str, text: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET state = ?, result_text = ? WHERE id = ?",
                (state, text, job_id),
            )
            self._conn.commit()
            event = self._done.get(job_id)
        if event is not None:
            event.set()


def _message(state: str, detail: str) -> str:
    if state == "queued":
        return (
            "Waiting for an open slot. Tell the user it is waiting. "
            "Call get_job_status with this job_id later; do not poll in a loop."
        )
    if state == "done":
        return "Transcription is done. Call get_job_result for the words."
    if state == "failed":
        return detail
    if state == "cancelled":
        return "Cancelled. Call get_job_result for any pieces that finished."
    return (
        "Still transcribing. Tell the user it is running. "
        "Call get_job_status with this job_id later; do not poll in a loop."
    )


def _joined(store: JobStore, job_id: str) -> str:
    return stitch_transcripts(chunk.text for chunk in store.chunks(job_id))


def _call_with_cancel(fn, args: tuple[object, ...], cancelled: threading.Event):
    params = list(inspect.signature(fn).parameters.values())
    if any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params):
        return fn(*args, cancelled)
    positional = [
        param
        for param in params
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) > len(args):
        return fn(*args, cancelled)
    if any(
        param.name == "cancelled" and param.kind == inspect.Parameter.KEYWORD_ONLY
        for param in params
    ):
        return fn(*args, cancelled=cancelled)
    return fn(*args)


@contextlib.contextmanager
def _acquire_slot(
    semaphore: threading.Semaphore | None,
    abort_event: threading.Event,
) -> Iterator[None]:
    if semaphore is None:
        yield
        return
    while not semaphore.acquire(timeout=0.05):
        if abort_event.is_set():
            raise RuntimeError("aborted")
    try:
        if abort_event.is_set():
            raise RuntimeError("aborted")
        yield
    finally:
        semaphore.release()


def run_job(
    store: JobStore,
    job_id: str,
    pieces: list[tuple[float, float]],
    piece,
    work: Path,
    *,
    cancelled: threading.Event | None = None,
    max_concurrency: int = 1,
    request_semaphore: threading.Semaphore | None = None,
) -> str:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    bound = cancelled is None
    cancel_event = store.bind_cancel(job_id) if cancelled is None else cancelled
    try:
        store.mark_running(job_id)
        store.set_chunks_total(job_id, len(pieces))
        if cancel_event.is_set():
            text = _joined(store, job_id)
            store.mark_cancelled(job_id, text)
            return text
        completed = store.completed_chunk_indices(job_id)
        pending = [
            (index, start_s, end_s)
            for index, (start_s, end_s) in enumerate(pieces)
            if index not in completed
        ]
        if max_concurrency == 1 or len(pending) <= 1:
            for index, start_s, end_s in pending:
                if cancel_event.is_set():
                    text = _joined(store, job_id)
                    store.mark_cancelled(job_id, text)
                    return text
                try:
                    with _acquire_slot(request_semaphore, cancel_event):
                        text = piece(start_s, end_s, cancel_event, work)
                except Exception:
                    if cancel_event.is_set():
                        kept = _joined(store, job_id)
                        store.mark_cancelled(job_id, kept)
                        return kept
                    raise
                if cancel_event.is_set():
                    kept = _joined(store, job_id)
                    store.mark_cancelled(job_id, kept)
                    return kept
                store.save_chunk(job_id, index, start_s, end_s, text)
        else:
            abort_event = threading.Event()
            relay_done = threading.Event()
            error_lock = threading.Lock()
            first_error: Exception | None = None

            def relay_cancel() -> None:
                while not relay_done.is_set() and not abort_event.is_set():
                    if cancel_event.wait(0.02):
                        abort_event.set()
                        return

            relay_thread = threading.Thread(target=relay_cancel, daemon=True)
            relay_thread.start()

            def run_one(index: int, start_s: float, end_s: float) -> None:
                nonlocal first_error
                if abort_event.is_set() or cancel_event.is_set():
                    return
                try:
                    with _acquire_slot(request_semaphore, abort_event):
                        if abort_event.is_set() or cancel_event.is_set():
                            return
                        text = piece(start_s, end_s, abort_event, work)
                    if cancel_event.is_set():
                        return
                    store.save_chunk(job_id, index, start_s, end_s, text)
                except Exception as exc:
                    if cancel_event.is_set():
                        abort_event.set()
                        return
                    with error_lock:
                        if first_error is None:
                            first_error = exc
                    abort_event.set()

            try:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(max_concurrency, len(pending))
                ) as executor:
                    futures = [
                        executor.submit(run_one, index, start_s, end_s)
                        for index, start_s, end_s in pending
                    ]
                    for future in concurrent.futures.as_completed(futures):
                        if abort_event.is_set():
                            for pending_future in futures:
                                pending_future.cancel()
                        with contextlib.suppress(concurrent.futures.CancelledError):
                            future.result()
            finally:
                relay_done.set()
                relay_thread.join(timeout=1)

            if cancel_event.is_set():
                kept = _joined(store, job_id)
                store.mark_cancelled(job_id, kept)
                return kept
            if first_error is not None:
                raise first_error

        text = _joined(store, job_id)
        store.finish(job_id, text)
        return text
    finally:
        if bound:
            store.unbind_cancel(job_id)


class Jobs:
    def __init__(
        self,
        path: Path,
        *,
        plan,
        transcribe_piece,
        prepare=None,
        work_root: Path | None = None,
        max_concurrency: int = 1,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self._store = JobStore(path)
        self._plan = plan
        self._transcribe_piece = transcribe_piece
        self._prepare = prepare
        self._work_root = work_root
        self._max_concurrency = max_concurrency
        self._threads: dict[str, threading.Thread] = {}
        self._threads_lock = threading.Lock()
        self._slot = threading.BoundedSemaphore(max_concurrency)
        self._request_semaphore = threading.BoundedSemaphore(max_concurrency)

    def transcribe(
        self,
        audio: Path,
        settings: dict[str, object],
        *,
        wait_seconds: float,
        source_kind: str = "file",
        source_ref: str | None = None,
    ):
        job = self._store.submit(audio, settings, source_kind=source_kind, source_ref=source_ref)
        if job.cached:
            text = self._store.result_text(job.id)
            total_chars = len(text)
            if total_chars <= _INLINE_CACHED_CHARS:
                return {
                    "job_id": job.id,
                    "cached": True,
                    "state": "done",
                    "total_chars": total_chars,
                    "text": text,
                    "message_for_agent": "Already done (cached). The result is included in text.",
                }
            return {
                "job_id": job.id,
                "cached": True,
                "state": "done",
                "total_chars": total_chars,
                "message_for_agent": (
                    f"Already done (cached, {total_chars} chars). "
                    "Call get_job_result with this job_id to read it in pages."
                ),
            }
        self._start(job.id, audio, settings)
        if wait_seconds and self._store.wait_until_settled(job.id, wait_seconds):
            loaded = self._store.get(job.id)
            if loaded.state == "done":
                return self._store.result_text(job.id)
        loaded = self._store.get(job.id)
        return {
            "job_id": job.id,
            "state": loaded.state,
            "cached": False,
            "message_for_agent": _message(loaded.state, self._store.result_text(job.id)),
        }

    def status(self, job_id: str, wait_seconds: float = 0) -> dict[str, object]:
        self._store.get(job_id)
        if wait_seconds:
            self._store.wait_until_settled(job_id, wait_seconds)
        loaded = self._store.get(job_id)
        text = self._store.result_text(job_id)
        progress: dict[str, int | None] = {
            "chunks_done": len(self._store.chunks(job_id)),
            "chunks_total": self._store.chunks_total(job_id),
        }
        payload: dict[str, object] = {
            "job_id": loaded.id,
            "state": loaded.state,
            "progress": progress,
            "message_for_agent": _message(loaded.state, text),
        }
        if loaded.state in {"done", "cancelled"}:
            payload["total_chars"] = len(text)
        return payload

    def cancel(self, job_id: str) -> dict[str, object]:
        self._store.get(job_id)
        loaded = self._store.get(job_id)
        if loaded.state in {"done", "cancelled", "failed"}:
            return self.status(job_id)
        self._store.request_cancel(job_id)
        with self._threads_lock:
            thread = self._threads.get(job_id)
            alive = thread is not None and thread.is_alive()
        if not alive:
            self._store.mark_cancelled(job_id, _joined(self._store, job_id))
        return self.status(job_id)

    def result(self, job_id: str, offset: int | None = None, limit: int | None = None) -> str:
        text = self._store.result_text(job_id)
        if offset is None:
            return text
        end = None if limit is None else offset + limit
        return text[offset:end]

    def result_page(self, job_id: str, *, offset: int = 0, limit: int = 8000) -> dict[str, object]:
        if offset < 0:
            raise ValueError("offset must be 0 or more")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        text = self._store.result_text(job_id)
        total_chars = len(text)
        chunk = text[offset : offset + limit]
        next_offset = offset + len(chunk)
        has_more = next_offset < total_chars
        return {
            "text": chunk,
            "offset": offset,
            "returned": len(chunk),
            "total_chars": total_chars,
            "has_more": has_more,
            "next_offset": next_offset if has_more else None,
        }

    def list(self, *, state: str = "", limit: int = 20) -> list[dict[str, object]]:
        return self._store.list_jobs(state=state, limit=limit)

    def resume_queued(self) -> int:
        queued = self._store.queued_jobs()
        for job_id, audio, settings in queued:
            self._start(job_id, audio, settings)
        return len(queued)

    def close(self) -> None:
        with self._threads_lock:
            threads = list(self._threads.values())
        for thread in threads:
            thread.join(timeout=5)
        self._store.close()

    def _start(self, job_id: str, audio: Path, settings: dict[str, object]) -> None:
        with self._threads_lock:
            running = self._threads.get(job_id)
            if running is not None and running.is_alive():
                return

            def work() -> None:
                with self._slot:
                    if self._store.get(job_id).state in {"cancelled", "done", "failed"}:
                        return
                    cancelled = self._store.bind_cancel(job_id)
                    temp_base: Path | None = None
                    if self._work_root is not None:
                        temp_base = self._work_root / "tmp"
                        temp_base.mkdir(parents=True, exist_ok=True)
                    folder = Path(tempfile.mkdtemp(prefix="nemo-job-", dir=temp_base))
                    try:
                        if cancelled.is_set():
                            self._store.mark_cancelled(job_id, _joined(self._store, job_id))
                            return
                        self._store.mark_running(job_id)
                        if self._prepare is not None:
                            with _acquire_slot(self._request_semaphore, cancelled):
                                _call_with_cancel(
                                    self._prepare, (audio, settings, folder), cancelled
                                )
                            if cancelled.is_set():
                                self._store.mark_cancelled(job_id, _joined(self._store, job_id))
                                return
                        spans = _call_with_cancel(self._plan, (audio, settings, folder), cancelled)
                        self._store.set_chunks_total(job_id, len(spans))
                        if cancelled.is_set():
                            self._store.mark_cancelled(job_id, _joined(self._store, job_id))
                            return

                        def one(
                            start_s: float,
                            end_s: float,
                            cancel_event: threading.Event,
                            work_path: Path,
                        ) -> str:
                            return self._transcribe_piece(
                                audio, settings, start_s, end_s, cancel_event, work_path
                            )

                        run_job(
                            self._store,
                            job_id,
                            spans,
                            one,
                            folder,
                            cancelled=cancelled,
                            max_concurrency=self._max_concurrency,
                            request_semaphore=self._request_semaphore,
                        )
                    except Exception as exc:
                        if cancelled.is_set():
                            if self._store.get(job_id).state not in {"done", "cancelled", "failed"}:
                                self._store.mark_cancelled(job_id, _joined(self._store, job_id))
                        elif self._store.get(job_id).state not in {"done", "cancelled", "failed"}:
                            self._store.fail(job_id, str(exc))
                    finally:
                        self._store.unbind_cancel(job_id)
                        shutil.rmtree(folder, ignore_errors=True)

            thread = threading.Thread(target=work, daemon=True)
            self._threads[job_id] = thread
            thread.start()
