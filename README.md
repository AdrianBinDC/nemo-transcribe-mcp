# Nemotron Transcribe MCP

[![CI](https://github.com/AdrianBinDC/nemo-transcribe-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/AdrianBinDC/nemo-transcribe-mcp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![MCP](https://img.shields.io/badge/MCP-server-111111.svg)](https://modelcontextprotocol.io)
[![uv](https://img.shields.io/badge/packaging-uv-DE5FE9.svg)](https://docs.astral.sh/uv/)

An [MCP](https://modelcontextprotocol.io) server for NVIDIA's [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) that lets coding and chat agents work directly with audio. Point it at a local recording or YouTube link to transcribe, label speakers, translate, or answer questions—all against a vLLM endpoint you host, so **your audio never leaves your machine or LAN.**

## 🎙️ What your agent can do

- **Feed it the whole thing.** Three hours, one call. The server finds natural pauses, splits the audio, and hands back one seamless transcript.
- **Track who said what.** Up to eight speakers, kept consistent across the whole recording. Uncertain joins are flagged instead of guessed.
- **Get the transcript you need.** Every "um" for the record (`verbatim`), a clean read for sharing (`clean`), exact URLs and commands for technical talks (`technical`), or unpunctuated `raw_dictation`.
- **Cross the language barrier.** Detect the spoken language and translate with English on either side. See the [language matrix](docs/languages.md).
- **Skip to the answer.** "What did they decide in minutes 40–55?" gets an answer, not a transcript to read.
- **Built for long jobs.** Work runs in the background, picks up where it left off after an interruption, and returns results in pages your agent can actually read.

## ✨ What it looks like

An illustrative session:

```text
You:   Transcribe ~/audio/team-offsite.m4a and label who's talking.
Agent: That's a long one. I've started a background job and will check back.
       ...
       <spk:0> Okay, let's start with the launch date.
       <spk:1> I'd push it a week. QA needs more time.
       <spk:0> Agreed. Let's say the fourteenth.

You:   Between minutes 40 and 55, what did they decide about the launch date?
Agent: They agreed to move the launch to the fourteenth.
```

**A 2 h 47 min podcast, speaker-labelled, in about 18 minutes.** That's roughly **9× real time** on a DGX Spark (GB10) running the NVFP4 checkpoint with vLLM 0.32.0.

## ⚡ Up and running in three commands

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
| `transcribe`        | Speech to text (use this for full-episode summary, then summarize text) |
| `translate`         | Translate speech with English on either side                            |
| `ask_about_audio`   | Short Q&A on a clip or time range (not full-episode summary)            |
| `identify_language` | Identify the spoken language from a short speech sample                 |
| `list_languages`    | Return the language and translation support matrix                      |
| `get_job_status`    | Check a background job, optionally waiting for it to finish             |
| `get_job_result`    | Read result text in pages so long transcripts do not flood the chat     |
| `list_jobs`         | List recent jobs or recover a job id                                    |
| `cancel_job`        | Stop a job; completed pieces remain readable                            |

See the [full tool reference](docs/tools.md) for inputs, defaults, styles, and the job workflow.

## Go deeper

- [Architecture and long-audio handling](docs/architecture.md): chunking, speaker matching, token budgets, retries, and job durability.
- [Performance notes](docs/performance.md): where time goes under load, Q&A vs transcribe, and follow-ups.
- [Language matrix](docs/languages.md): transcription, translation, and language-ID support.
- [Tool reference](docs/tools.md): every input, output, style, and job operation.

## ⚠️ What it doesn't do (yet)

- No word timestamps yet, so no SRT/VTT output.
- Not yet exposed: vocabulary hints, nearest-speaker-only transcription, and PII tagging.
- Audio Q&A was only evaluated in English, does not auto-chunk, and accepts spans up to about 59 minutes. For full-episode summary, transcribe first.

## Development

```bash
uv run pytest --cov=nemo_transcribe_mcp --cov-report=term-missing
uv run ruff check . && uv run ruff format --check .
uv run vulture
npm install && npm run check:yaml
```

Tests need `ffmpeg` but not a model or GPU. CI runs the same checks on every pull request.
