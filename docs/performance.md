# Performance notes

This server is an HTTP client. Wall time for a job is almost entirely the Nemotron Transcribe vLLM endpoint, not MCP CPU. Under load, expect the MCP container to stay near-idle while the model process uses the GPU.

## Observed timings (Audio Q&A)

On a shared Spark GPU, `ask_about_audio` with reasoning (thinking enabled) logged roughly:

| Audio span | Wall time (`request_done`) | Approx. realtime factor |
| ---------- | -------------------------- | ----------------------- |
| ~1664 s (~28 min) | ~140–161 s | ~10–12× realtime |

Extrapolating that rate, about one hour of Q&A audio is on the order of **5–6 minutes** of wall time. That path is the wrong tool for full-episode summary; prefer `transcribe` then summarize the text (see [tools.md](tools.md)).

A clean **`transcribe` RTF baseline** on a ~1 h file is still needed before changing serve flags or chunk sizes. Record `pieces_planned`, per-piece `request_done` `duration_ms`, and end-to-end job time.

## Bottlenecks to watch

1. **Tool choice** — Audio Q&A enables a large thinking budget. Transcription does not. Episode summary should use `transcribe`.
2. **Shared GPU** — If another model holds most VRAM, Nemotron may run with a low `--gpu-memory-utilization` and small `--max-num-seqs`. Upstream Nemotron Transcribe recipes often use much higher utilization and sequence counts when the card is dedicated.
3. **Request body size** — The client posts base64 WAV. About 55 minutes of 16 kHz mono 16-bit PCM is on the order of **~140 MB** of JSON before the model starts.
4. **Chunk count vs concurrency** — Chunks are capped near 55 minutes (`HARD_MAX_S = 3300`). A ~1 h episode is often one or two pieces, so `NEMOTRON_MAX_CONCURRENCY` helps little for a single job until there are more pieces.
5. **Prefill batching** — Long spans create tens of thousands of audio tokens. A modest `--max-num-batched-tokens` (for example 4096, matching common recipes) means heavily chunked prefill.

## MCP-safe follow-ups

- Prefer transcript-first workflows in agent instructions (already documented).
- Measure plain `transcribe` RTF before tuning.
- Only then consider: smaller chunk caps for more parallelism, payload/transport experiments, or a dedicated-GPU serve profile with a co-tenancy plan.

Do not raise vLLM GPU utilization blindly while another large model shares the card.
