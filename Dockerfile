# MCP client image only. Does not include model weights or vLLM.
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN UV_PYTHON_DOWNLOADS=never uv sync --frozen --no-dev --no-editable --no-cache \
    && useradd --create-home --uid 1000 mcp \
    && mkdir -p /data/audio /data/work \
    && chown -R mcp:mcp /data /app

ENV PATH="/app/.venv/bin:$PATH"

USER mcp

# Settings come from Compose env_file / environment at start time — not baked in.
CMD ["nemo-transcribe-mcp"]
