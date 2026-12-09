import base64
import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from nemo_transcribe_mcp.setupcheck import ffprobe_version, list_model_ids, run_doctor, run_init

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"


def _models(base_url: str) -> list[str]:
    if base_url == "http://127.0.0.1:8000/v1":
        return ["some-other-model"]
    if base_url == "http://127.0.0.1:8010/v1":
        return [MODEL]
    raise OSError(base_url)


def _cursor_config(text: str) -> dict[str, object]:
    line = next(item for item in text.splitlines() if item.startswith("cursor://"))
    encoded = parse_qs(urlparse(line).query)["config"][0]
    return json.loads(base64.b64decode(encoded))


def test_init_saves_the_transcribe_server_and_prints_the_cursor_line(
    tmp_path: Path, capsys
) -> None:
    path = tmp_path / "config.toml"

    code = run_init(
        [],
        config_path=path,
        list_models=_models,
        ffmpeg_version=lambda: "ffmpeg version 7",
        environ={"NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1"},
    )

    out = capsys.readouterr().out
    saved = path.read_text(encoding="utf-8")
    assert code == 0
    assert 'base_url = "http://127.0.0.1:8010/v1"' in saved
    assert MODEL in saved
    assert "off" in out.lower()
    assert _cursor_config(out) == {"command": "uvx", "args": ["nemo-transcribe-mcp"]}


def test_init_stops_when_no_transcribe_server_answers(tmp_path: Path, capsys) -> None:
    path = tmp_path / "config.toml"

    def down(base_url: str) -> list[str]:
        raise OSError(base_url)

    code = run_init(
        [],
        config_path=path,
        list_models=down,
        ffmpeg_version=lambda: "ffmpeg version 7",
        environ={},
    )

    assert code == 1
    assert not path.exists()
    assert "--base-url" in capsys.readouterr().out


def test_init_stops_when_ffmpeg_is_missing(tmp_path: Path, capsys) -> None:
    code = run_init(
        ["--base-url", "http://127.0.0.1:8010/v1"],
        config_path=tmp_path / "config.toml",
        list_models=_models,
        ffmpeg_version=lambda: None,
    )

    assert code == 1
    assert "ffmpeg" in capsys.readouterr().out.lower()


def test_init_stops_when_ffprobe_is_missing(tmp_path: Path, capsys) -> None:
    code = run_init(
        ["--base-url", "http://127.0.0.1:8010/v1"],
        config_path=tmp_path / "config.toml",
        list_models=_models,
        ffmpeg_version=lambda: "ffmpeg version 7",
        ffprobe_version=lambda: None,
        environ={},
    )

    out = capsys.readouterr().out.lower()
    assert code == 1
    assert "ffprobe is missing" in out


def test_doctor_reports_word_timestamps_off(tmp_path: Path, capsys) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'base_url = "http://127.0.0.1:8010/v1"\nmodel = "{MODEL}"\n', encoding="utf-8")

    code = run_doctor(
        config_path=path, list_models=_models, ffmpeg_version=lambda: "ffmpeg version 7"
    )

    out = capsys.readouterr().out.lower()
    assert code == 0
    assert "off" in out
    assert "ffmpeg" in out
    assert "ffprobe ok" in out


def test_doctor_fails_when_the_endpoint_is_down(tmp_path: Path, capsys) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'base_url = "http://127.0.0.1:8010/v1"\nmodel = "{MODEL}"\n', encoding="utf-8")

    def down(base_url: str) -> list[str]:
        raise OSError(base_url)

    code = run_doctor(config_path=path, list_models=down, ffmpeg_version=lambda: "ffmpeg version 7")

    assert code == 1
    assert "endpoint" in capsys.readouterr().out.lower()


def test_doctor_fails_when_ffprobe_is_missing(tmp_path: Path, capsys) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'base_url = "http://127.0.0.1:8010/v1"\nmodel = "{MODEL}"\n', encoding="utf-8")

    code = run_doctor(
        config_path=path,
        list_models=_models,
        ffmpeg_version=lambda: "ffmpeg version 7",
        ffprobe_version=lambda: None,
        environ={},
    )

    out = capsys.readouterr().out.lower()
    assert code == 1
    assert "ffprobe is missing" in out


def test_list_model_ids_sends_bearer_header_only_when_api_key_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, str] | None] = []

    def fake_get(
        url: str, *, headers: dict[str, str] | None = None, timeout: float = 0
    ) -> httpx.Response:
        seen.append(headers)
        return httpx.Response(
            200, json={"data": [{"id": MODEL}]}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", fake_get)

    assert list_model_ids("http://127.0.0.1:8010/v1/", api_key="secret-token") == [MODEL]
    assert list_model_ids("http://127.0.0.1:8010/v1") == [MODEL]
    assert seen == [{"Authorization": "Bearer secret-token"}, None]


def test_init_and_doctor_forward_api_key_with_env_overriding_saved_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        f'base_url = "http://127.0.0.1:8010/v1"\nmodel = "{MODEL}"\napi_key = "saved-key"\n',
        encoding="utf-8",
    )
    seen: list[dict[str, str] | None] = []

    def fake_get(
        url: str, *, headers: dict[str, str] | None = None, timeout: float = 0
    ) -> httpx.Response:
        seen.append(headers)
        return httpx.Response(
            200, json={"data": [{"id": MODEL}]}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", fake_get)

    assert (
        run_init(
            ["--base-url", "http://127.0.0.1:8010/v1"],
            config_path=path,
            ffmpeg_version=lambda: "ffmpeg version 7",
            ffprobe_version=lambda: "ffprobe version 7",
            environ={"NEMOTRON_API_KEY": "env-key"},
        )
        == 0
    )
    assert (
        run_doctor(
            config_path=path,
            ffmpeg_version=lambda: "ffmpeg version 7",
            ffprobe_version=lambda: "ffprobe version 7",
            environ={},
        )
        == 0
    )
    assert seen == [
        {"Authorization": "Bearer env-key"},
        {"Authorization": "Bearer saved-key"},
    ]


def test_doctor_prefers_env_and_dotenv_over_stale_config_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        f'base_url = "http://stale.invalid:9999/v1"\nmodel = "{MODEL}"\n',
        encoding="utf-8",
    )

    # Env mapping overrides stale config.toml
    code = run_doctor(
        config_path=path,
        list_models=_models,
        ffmpeg_version=lambda: "ffmpeg version 7",
        ffprobe_version=lambda: "ffprobe version 7",
        environ={"NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1"},
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "endpoint ok http://127.0.0.1:8010/v1" in out

    # .env overrides stale config.toml when environ is None
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NEMOTRON_BASE_URL", raising=False)
    (tmp_path / ".env").write_text("NEMOTRON_BASE_URL=http://127.0.0.1:8010/v1\n", encoding="utf-8")
    code = run_doctor(
        config_path=path,
        list_models=_models,
        ffmpeg_version=lambda: "ffmpeg version 7",
        ffprobe_version=lambda: "ffprobe version 7",
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "endpoint ok http://127.0.0.1:8010/v1" in out

    # Falls back to config.toml when env is unset
    path.write_text(f'base_url = "http://127.0.0.1:8010/v1"\nmodel = "{MODEL}"\n', encoding="utf-8")
    code = run_doctor(
        config_path=path,
        list_models=_models,
        ffmpeg_version=lambda: "ffmpeg version 7",
        ffprobe_version=lambda: "ffprobe version 7",
        environ={},
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "endpoint ok http://127.0.0.1:8010/v1" in out

    # Explicit base_url overrides env
    code = run_doctor(
        config_path=path,
        list_models=_models,
        ffmpeg_version=lambda: "ffmpeg version 7",
        ffprobe_version=lambda: "ffprobe version 7",
        base_url="http://127.0.0.1:8010/v1/",
        environ={"NEMOTRON_BASE_URL": "http://stale.invalid:9999/v1"},
    )
    assert code == 0


def test_init_preserves_existing_config_keys_and_escapes_toml_values(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        'api_key = "keep\\"me\\\\secret"\n'
        'log_level = "DEBUG"\n'
        "mcp_port = 9090\n"
        "enabled = true\n"
        'tags = ["one", "two"]\n'
        "nested = {flag = false, count = 2}\n"
        '"spaced key" = "value"\n',
        encoding="utf-8",
    )
    tricky_model = 'nvidia/transcribe-"quoted"\\path\nline2'

    code = run_init(
        ["--base-url", 'http://127.0.0.1:8010/v1?a="1"\\2'],
        config_path=path,
        list_models=lambda _url: [tricky_model],
        ffmpeg_version=lambda: "ffmpeg version 7",
        ffprobe_version=lambda: "ffprobe version 7",
        environ={},
    )

    assert code == 0
    parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    assert parsed == {
        "api_key": 'keep"me\\secret',
        "log_level": "DEBUG",
        "mcp_port": 9090,
        "enabled": True,
        "tags": ["one", "two"],
        "nested": {"flag": False, "count": 2},
        "spaced key": "value",
        "base_url": 'http://127.0.0.1:8010/v1?a="1"\\2',
        "model": tricky_model,
    }


def test_ffprobe_version_reports_first_line_or_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert ffprobe_version() is None

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            ["ffprobe", "-version"], 0, stdout="ffprobe version 7.1\nline2\n", stderr=""
        ),
    )
    assert ffprobe_version() == "ffprobe version 7.1"
