# Architecture

`nemo-transcribe-mcp` is an MCP server and HTTP client for an already-running Nemotron 3.5 Transcribe vLLM endpoint. It does not load model weights or start vLLM.

```mermaid
flowchart LR
  subgraph server["nemo-transcribe-mcp"]
    Tools["Tools"] --> Jobs["Job queue (SQLite)"]
    Jobs --> Planner["ffmpeg + chunking"]
    Planner --> Client["Requests"]
    Client --> Stitcher["Stitching + speaker matching"]
  end
  Agent["MCP client"] -->|"stdio or HTTP"| Tools
  Client -->|"chat/completions"| Model["vLLM: Nemotron 3.5 Transcribe"]
```

## One endpoint, task-specific handling

Nemotron 3.5 Transcribe is a language model with speech and speaker encoders attached (34B parameters, about 4.3B active). One chat endpoint handles every task, and the prompt selects the task. Each task needs different prompts, sampling, and token limits, and a request can hold only about an hour of audio.

| Task           | Model constraint                                              | What the server does                                           |
| -------------- | ------------------------------------------------------------- | -------------------------------------------------------------- |
| Transcription  | Prompt wording sets the style                                 | Four styles from versioned prompt templates                    |
| Speaker labels | Tags up to 8 speakers, but numbering restarts every request   | Matches labels across chunks                                   |
| Long audio     | About 1 hour per request                                      | Splits at pauses into ≤55 min pieces, then joins them          |
| Translation    | English must be one side                                      | Checks the pair; detects the source language if not given      |
| Language ID    | Fixed label set                                               | Samples 10 s of speech, skipping leading silence               |
| Audio Q&A      | Reasoning mode, 20,480-token completion cap (16,384 thinking) | Uses the card's reasoning settings; rejects spans over ~59 min |

## Long files

Audio is converted to 16 kHz mono 16-bit PCM. Files over 55 minutes are cut at the longest pause in the last 20% of each window. If there is no suitable pause, a relaxed silence pass is tried, then a hard cut with 5 seconds of overlap so no words are lost. Repeated words at each join are removed when the transcript is stitched.

## Speakers across chunks

The model distinguishes up to eight speakers and tags each turn:

```text
<spk:0> Okay, let's start with the launch date.
<spk:1> I'd push it a week. QA needs more time.
<spk:0> Agreed. Let's say the fourteenth.
```

Speaker numbering restarts at `0` on every request. With speaker labels enabled, each piece repeats 10 seconds of audio from the previous piece after a silence cut (5 seconds after a hard cut). The overlapping words show which new label matches which old one. If agreement is under 60% or the match is ambiguous, the transcript gets a `[speaker-join-uncertain <confidence>]` marker instead of a guess.

> **Note:** Speaker tags depend on the model emitting them. The model card's speaker-attribution prompt explicitly asks for `<spk:n>` tags; the server's current transcription prompts do not. If the model does not emit tags, the stitching logic has nothing to match and the transcript comes back untagged. Confirm tags are emitted end-to-end before relying on this feature.

## Token budgets and retries

Audio costs 12.5 tokens per second. For transcription and translation, the completion budget is:

```text
max_tokens = 65536 - ceil(seconds * 12.5) - 512
```

If `finish_reason` is `length`, the transcript was cut off. The server treats that span as incomplete, splits it in half, and retries each half. Audio Q&A reserves 20,480 completion tokens, leaving 44,544 audio tokens after the 512-token pad—about 59 minutes.

## Jobs

Long work runs in the background. Each long-running tool waits up to `wait_seconds` (default 25), then returns a job id and a note telling the agent what to do next. Jobs are stored in SQLite. Repeat requests return cached results, an interrupted job resumes from completed pieces when requested again, and results can be read in pages.

Set `NEMOTRON_MAX_CONCURRENCY` (default `1`) to match or stay below the vLLM server's `--max-num-seqs` (for example, `2`–`4`) to dispatch multiple chunks and jobs in parallel. A shared semaphore caps total simultaneous vLLM requests across all running chunks, jobs, and translation language-ID `prepare` calls. Chunks are persisted in SQLite as each completes—even out of order—so interrupted jobs skip only already-saved chunk indices, and the final transcript is always stitched and speaker-matched in chronological chunk order.

## Transports and operations

- **stdio** for local MCP clients.
- **Streamable HTTP** with bearer-token authentication and a `/healthz` endpoint.
- **JSON or text logs** with bearer tokens and secrets redacted.
- **`init` and `doctor`** commands for configuration and endpoint checks.
- **Local path confinement** through `AUDIO_ROOT`; YouTube audio is cached under `WORK_ROOT`.

For wall-time expectations under load (Q&A vs `transcribe`, GPU sharing, payload size), see [performance.md](performance.md).
