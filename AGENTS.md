# Agents

`nemo-transcribe-mcp` is an MCP server acting as an HTTP client to an already-running Nemotron 3.5 Transcribe vLLM endpoint (`NEMOTRON_BASE_URL`). It does not load model weights or start vLLM.

## Module map

All package code lives under `src/nemo_transcribe_mcp/`:

- `cli.py` — CLI entrypoint, MCP server/tool registration, stdio and HTTP transports (with ASGI bearer auth and `/healthz`).
- `jobs.py` — SQLite-backed background job queue, idempotent caching, resumable chunk execution, cancellation, and paged result reads.
- `transcribe.py` — vLLM chat-completions client, audio preparation/slicing, cutoff detection (`IncompleteTranscript`), and recursive halving retry.
- `plan.py` — Chunk planning at silence boundaries, speech-window selection, transcript stitching, and cross-chunk speaker label alignment.
- `audio.py` — `ffmpeg` helpers for 16 kHz mono 16-bit PCM normalization, PCM slicing, and `silencedetect`.
- `tokens.py` — Context window math (`65536` context, `12.5` audio tokens/s, `512` token pad) and audio Q&A span checks (`QA_MAX_TOKENS = 20480` completion reserve -> `44544` audio tokens, ~59 min).
- `prompts.py` — Cached loader and formatters for versioned prompt templates in `prompts.yaml`.
- `languages.py` — Language matrix, locale lookup, translation pair validation, and low-confidence language-ID notes from `languages.yaml`.
- `youtube.py` — Local path confinement (`AUDIO_ROOT`), YouTube URL parsing, and `yt-dlp` audio caching under `WORK_ROOT`.
- `config.py` — Precedence-ordered configuration loading (environment, `.env`, `config.toml`) and defaults.
- `setupcheck.py` — `init` and `doctor` CLI commands (endpoint/model probing, `ffmpeg` check, config setup).
- `logsetup.py` — Structured JSON/text logging with bearer-token and secret redaction.

## Model and endpoint constraints

- **Audio format:** Normalize to 16 kHz mono 16-bit PCM (`pcm_s16le`) before upload; send one audio file per request.
- **Token budget:** `max_tokens = 65536 - ceil(seconds * 12.5) - 512`. Do not send a fixed `16384` for transcription/translation. Audio Q&A reserves `QA_MAX_TOKENS = 20480` completion tokens (covering `reasoning_budget = 16384` plus `1024` finish allowance in `thinking_token_budget = 17408` and the final answer), leaving `65536 - 20480 - 512 = 44544` audio tokens (~59.3 min, within the 1-hour single-request limit).
- **Cutoffs:** `finish_reason == "length"` means the transcript was cut off. Treat it as incomplete (`IncompleteTranscript`), split the span in half, and retry.
- **Speakers:** Speaker tags are `<spk:0>` .. `<spk:7>` and restart at `0` on every request. The model does not write markdown. Across chunks, match speaker labels over the overlap; mark uncertain joins with `[speaker-join-uncertain]`.
- **Timestamps:** Word timestamps are not returned by this server. Do not generate SRT or VTT subtitles.
- **Long files:** Cap each chunk at 55 minutes (`3300` s). Run `silencedetect` and cut at the longest pause in the last 20% of the window (falling back to a relaxed silence pass or a 5 s hard-cut overlap). Speaker jobs repeat 10 s of audio at each join for cross-chunk speaker alignment.

## Verification

Tests require `ffmpeg` but do not require a running model or GPU. Run before committing or opening a PR:

```bash
uv run pytest --cov=nemo_transcribe_mcp --cov-report=term-missing
uv run ruff check .
uv run ruff format --check .
uv run vulture
npm run check:yaml
```

Coverage must stay at or above the `fail_under` floor in `pyproject.toml` (82%), with zero Ruff or Vulture findings.

## Do not publish

- `tests/audio/` is gitignored. Do not commit audio files or transcripts.
- Do not put episode titles, politician names, or partisan show names in commits, PRs, issues, or docs.
- Do not include personal or machine-specific local paths in commits, PRs, issues, or docs.
