# Nemotron Transcribe MCP

[![CI](https://github.com/AdrianBinDC/nemo-transcribe-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/AdrianBinDC/nemo-transcribe-mcp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![MCP](https://img.shields.io/badge/MCP-server-111111.svg)](https://modelcontextprotocol.io)
[![uv](https://img.shields.io/badge/packaging-uv-DE5FE9.svg)](https://docs.astral.sh/uv/)

**Turn hours of audio into transcripts your agent can use.**

An [MCP](https://modelcontextprotocol.io) server for NVIDIA's [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B). Transcribe multi-hour recordings, keep up to eight speakers straight, translate, identify languages, and ask questions about any moment. It connects to a vLLM endpoint you already run; audio stays on your machine or LAN.

## 🎙️ What you can do

- **Transcribe hours of audio.** Pass a local file or YouTube link. Long recordings are split at natural pauses and stitched back into one transcript.
- **Keep speakers straight.** Label up to eight speakers and match their identities across chunks. Uncertain joins are flagged instead of guessed.
- **Choose the transcript style.** Keep every filler with `verbatim`, remove verbal clutter with `clean`, preserve technical strings with `technical`, or produce unpunctuated `raw_dictation`.
- **Translate and identify languages.** Detect the spoken language and translate with English on either side. See the [language matrix](docs/languages.md).
- **Ask about a recording.** Get an answer from a full clip or a specific time range without reading the whole transcript.
- **Hand off long jobs.** Background processing, cached repeat requests, resumable jobs, paged results, and cancellation keep long work agent-friendly.

## ✨ See it in action

```text
You:   Transcribe ~/audio/team-offsite.m4a and label who's talking.
Agent: <spk:0> Okay, let's start with the launch date.
       <spk:1> I'd push it a week. QA needs more time.
       <spk:0> Agreed. Let's say the fourteenth.

You:   Between minutes 40 and 55, what did they decide about the launch date?
Agent: They agreed to move the launch to the fourteenth.
```

**Real-world speed:** A 2 h 47 min podcast with speaker labels took about 18 minutes on an NVFP4 checkpoint on a DGX Spark (GB10), vLLM 0.32.0—about **9× real time**.

## ⚡ Quick start

You need a running Nemotron 3.5 Transcribe endpoint (see the [model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) for `vllm serve`). This server does not start the model. Settings go in `.env`; [`.env.example`](.env.example) documents each one.

### Local (stdio)

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and `ffmpeg`.

```bash
uv sync
cp .env.example .env               # set NEMOTRON_BASE_URL
uv run nemo-transcribe-mcp doctor  # checks endpoint, model, ffmpeg
```

Cursor config, run from this directory:

```json
{
  "mcpServers": {
    "nemo-transcribe": {
      "command": "uv",
      "args": ["run", "nemo-transcribe-mcp"]
    }
  }
}
```

### Docker (HTTP)

```bash
cp .env.example .env   # set NEMOTRON_BASE_URL and MCP_AUTH_TOKEN
docker compose up -d --build
curl -s http://127.0.0.1:8083/healthz
```

The MCP endpoint is `http://127.0.0.1:8083/mcp` with `Authorization: Bearer <MCP_AUTH_TOKEN>`. Put audio in `./audio` and pass it as `/data/audio/<file>`. For a model on the same host, use `host.docker.internal` in `NEMOTRON_BASE_URL`, not `localhost`.

<details>
<summary>Hermes HTTP client example</summary>

```yaml
# ~/.hermes/config.yaml
mcp_servers:
  nemo-transcribe:
    url: "http://127.0.0.1:8083/mcp"
    headers:
      Authorization: "Bearer YOUR_TOKEN_FROM_ENV"
    timeout: 300
```

</details>

## 🧰 Tools

`path` can be a local audio file or a YouTube link.

| Tool                | What it does                                                            |
| ------------------- | ----------------------------------------------------------------------- |
| `transcribe`        | Speech to text, with optional speaker labels and four transcript styles |
| `translate`         | Translate speech with English on either side                            |
| `ask_about_audio`   | Answer a question about a clip or a selected time range                 |
| `identify_language` | Identify the spoken language from a short speech sample                 |
| `list_languages`    | Return the language and translation support matrix                      |
| `get_job_status`    | Check a background job, optionally waiting for it to finish             |
| `get_job_result`    | Read result text in pages so long transcripts do not flood the chat     |
| `list_jobs`         | List recent jobs or recover a job id                                    |
| `cancel_job`        | Stop a job; completed pieces remain readable                            |

See the [full tool reference](docs/tools.md) for inputs, defaults, styles, and the job workflow.

## Go deeper

- [Architecture and long-audio handling](docs/architecture.md): chunking, speaker matching, token budgets, retries, and job durability.
- [Language matrix](docs/languages.md): transcription, translation, and language-ID support.
- [Tool reference](docs/tools.md): every input, output, style, and job operation.

## ⚠️ Limitations

- No word timestamps yet, so no SRT/VTT output.
- Not yet exposed: vocabulary hints, nearest-speaker-only transcription, and PII tagging.
- Audio Q&A was only evaluated in English and accepts spans up to about 59 minutes.
- One job runs at a time.

## Development

```bash
uv run pytest --cov=nemo_transcribe_mcp --cov-report=term-missing
uv run ruff check . && uv run ruff format --check .
uv run vulture
npm install && npm run check:yaml
```

Tests need `ffmpeg` but not a model or GPU. CI runs the same checks on every pull request.
