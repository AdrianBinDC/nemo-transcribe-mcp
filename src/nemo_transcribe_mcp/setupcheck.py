import argparse
import base64
import datetime
import json
import shutil
import subprocess
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from urllib.parse import quote

import httpx

from nemo_transcribe_mcp.config import _environment

_BARE_KEY_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def list_model_ids(base_url: str, *, api_key: str = "") -> list[str]:
    token = api_key.strip()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    response = httpx.get(base_url.rstrip("/") + "/models", headers=headers, timeout=1.5)
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data", [])
    if not isinstance(data, list):
        return []
    return [
        item["id"] for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)
    ]


def _tool_version(name: str) -> str | None:
    if shutil.which(name) is None:
        return None
    proc = subprocess.run([name, "-version"], capture_output=True, text=True, check=False)
    lines = proc.stdout.splitlines()
    return lines[0] if lines else name


def ffmpeg_version() -> str | None:
    return _tool_version("ffmpeg")


def ffprobe_version() -> str | None:
    return _tool_version("ffprobe")


def cursor_install_line() -> str:
    raw = json.dumps(
        {"command": "uvx", "args": ["nemo-transcribe-mcp"]},
        separators=(",", ":"),
    ).encode()
    encoded = quote(base64.b64encode(raw).decode("ascii"), safe="")
    return f"cursor://anysphere.cursor-deeplink/mcp/install?name=nemo-transcribe&config={encoded}"


def _transcribe_model(model_ids: list[str]) -> str | None:
    for model_id in model_ids:
        if "transcribe" in model_id.lower():
            return model_id
    return None


def _find(list_models: Callable[[str], list[str]], urls: tuple[str, ...]) -> tuple[str, str] | None:
    for base_url in urls:
        try:
            model_id = _transcribe_model(list_models(base_url))
        except (OSError, httpx.HTTPError, ValueError, KeyError, TypeError):
            continue
        if model_id:
            return base_url, model_id
    return None


def _load_saved(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        loaded = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _saved_base_url(saved: Mapping[str, object]) -> str:
    base_url = saved.get("base_url")
    if isinstance(base_url, str) and base_url.strip():
        return base_url.strip().rstrip("/")
    return ""


def _api_key(env: Mapping[str, str], saved: Mapping[str, object]) -> str:
    from_env = env.get("NEMOTRON_API_KEY", "").strip()
    if from_env:
        return from_env
    from_file = saved.get("api_key", "")
    if isinstance(from_file, str) and from_file.strip():
        return from_file.strip()
    return ""


def _bind_list_models(
    list_models: Callable[[str], list[str]], api_key: str
) -> Callable[[str], list[str]]:
    if list_models is list_model_ids:
        return lambda url: list_model_ids(url, api_key=api_key)
    return list_models


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _toml_key(key: str) -> str:
    if key and all(ch in _BARE_KEY_CHARS for ch in key):
        return key
    return _toml_string(key)


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, datetime.date | datetime.time):
        return value.isoformat()
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        items = ", ".join(f"{_toml_key(str(k))} = {_toml_value(v)}" for k, v in value.items())
        return "{" + items + "}"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _write_config(path: Path, base_url: str, model: str) -> None:
    data = _load_saved(path)
    data["base_url"] = base_url
    data["model"] = model
    lines = [f"{_toml_key(key)} = {_toml_value(value)}" for key, value in data.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _urls(explicit: str | None, env: Mapping[str, str]) -> tuple[str, ...]:
    if explicit and explicit.strip():
        return (explicit.strip().rstrip("/"),)
    configured = env.get("NEMOTRON_BASE_URL", "").strip().rstrip("/")
    if configured:
        return (configured,)
    return ()


def run_init(
    argv: list[str],
    *,
    config_path: Path,
    list_models: Callable[[str], list[str]] = list_model_ids,
    ffmpeg_version: Callable[[], str | None] = ffmpeg_version,
    ffprobe_version: Callable[[], str | None] = ffprobe_version,
    environ: Mapping[str, str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="nemo-transcribe-mcp init")
    parser.add_argument("--base-url")
    args = parser.parse_args(argv)
    env = _environment(environ)
    saved = _load_saved(config_path)
    fetch_models = _bind_list_models(list_models, _api_key(env, saved))
    urls = _urls(args.base_url, env)
    found = _find(fetch_models, urls)
    if found is None:
        print("No Transcribe server found.")
        print("Point at one: nemo-transcribe-mcp init --base-url http://HOST:PORT/v1")
        return 1
    base_url, model = found
    _write_config(config_path, base_url, model)
    print(f"Found {model} at {base_url}")
    print(f"Saved {config_path}")
    version = ffmpeg_version()
    if version is None:
        print("ffmpeg is missing. Install ffmpeg, then run init again.")
        return 1
    print(f"ffmpeg ok {version}")
    probe_version = ffprobe_version()
    if probe_version is None:
        print("ffprobe is missing. Install ffmpeg (including ffprobe), then run init again.")
        return 1
    print(f"ffprobe ok {probe_version}")
    print("Word timestamps are off.")
    print("Paste this into Cursor:")
    print(cursor_install_line())
    return 0


def run_doctor(
    *,
    config_path: Path,
    list_models: Callable[[str], list[str]] = list_model_ids,
    ffmpeg_version: Callable[[], str | None] = ffmpeg_version,
    ffprobe_version: Callable[[], str | None] = ffprobe_version,
    base_url: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    env = _environment(environ)
    saved = _load_saved(config_path)
    fetch_models = _bind_list_models(list_models, _api_key(env, saved))
    env_url = env.get("NEMOTRON_BASE_URL", "").strip().rstrip("/")
    saved_url = _saved_base_url(saved)
    if base_url and base_url.strip():
        target = base_url.strip().rstrip("/")
    elif env_url:
        target = env_url
    elif saved_url:
        target = saved_url
    else:
        print("endpoint unreachable")
        print("Point at one: nemo-transcribe-mcp init --base-url http://HOST:PORT/v1")
        return 1
    problems = 0
    try:
        model_id = _transcribe_model(fetch_models(target))
    except (OSError, httpx.HTTPError, ValueError, KeyError, TypeError):
        print(f"endpoint unreachable {target}")
        return 1
    if model_id is None:
        print(f"endpoint has no Transcribe model {target}")
        problems += 1
    else:
        print(f"endpoint ok {target}")
        print(f"model ok {model_id}")
    version = ffmpeg_version()
    if version is None:
        print("ffmpeg is missing. Install ffmpeg, then run doctor again.")
        problems += 1
    else:
        print(f"ffmpeg ok {version}")
    probe_version = ffprobe_version()
    if probe_version is None:
        print("ffprobe is missing. Install ffmpeg (including ffprobe), then run doctor again.")
        problems += 1
    else:
        print(f"ffprobe ok {probe_version}")
    print("word timestamps off")
    return 1 if problems else 0
