from pathlib import Path

import pytest

from nemo_transcribe_mcp.config import load_config


def test_environment_overrides_saved_config(tmp_path: Path) -> None:
    saved = tmp_path / "config.toml"
    saved.write_text(
        'base_url = "http://127.0.0.1:8000/v1"\nmodel = "saved-model"\napi_key = "saved-key"\n'
    )

    config = load_config(
        {
            "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
            "NEMOTRON_MODEL": "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4",
            "NEMOTRON_API_KEY": "env-key",
        },
        path=saved,
    )

    assert config.base_url == "http://127.0.0.1:8010/v1"
    assert config.model == "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"
    assert config.api_key == "env-key"


def test_saved_config_is_used_when_environment_is_empty(tmp_path: Path) -> None:
    saved = tmp_path / "config.toml"
    saved.write_text(
        'base_url = "http://127.0.0.1:8010/v1"\n'
        'model = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"\n'
        'api_key = "file-key"\n'
    )

    config = load_config({}, path=saved)

    assert config.base_url == "http://127.0.0.1:8010/v1"
    assert config.model == "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"
    assert config.api_key == "file-key"


def test_log_level_comes_from_the_environment(tmp_path: Path) -> None:
    config = load_config(
        {
            "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
            "NEMOTRON_LOG_LEVEL": "debug",
            "NEMOTRON_LOG_FORMAT": "text",
        },
        path=tmp_path / "missing.toml",
    )

    assert config.log_level == "DEBUG"
    assert config.log_format == "text"


def test_source_language_is_blank_and_the_written_language_defaults_to_english(
    tmp_path: Path,
) -> None:
    config = load_config(
        {"NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1"},
        path=tmp_path / "missing.toml",
    )

    assert config.source_language == ""
    assert config.target_language == "en"


def test_language_accepts_a_code_or_a_name(tmp_path: Path) -> None:
    config = load_config(
        {
            "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
            "NEMOTRON_SOURCE_LANGUAGE": "Polish",
            "NEMOTRON_TARGET_LANGUAGE": "en",
        },
        path=tmp_path / "missing.toml",
    )

    assert config.source_language == "pl"
    assert config.target_language == "en"


def test_non_english_iso_codes_are_preserved(tmp_path: Path) -> None:
    config = load_config(
        {
            "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
            "NEMOTRON_SOURCE_LANGUAGE": "pl",
            "NEMOTRON_TARGET_LANGUAGE": "fr",
        },
        path=tmp_path / "missing.toml",
    )

    assert config.source_language == "pl"
    assert config.target_language == "fr"


def test_unknown_language_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NEMOTRON_TARGET_LANGUAGE"):
        load_config(
            {
                "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
                "NEMOTRON_TARGET_LANGUAGE": "Klingon",
            },
            path=tmp_path / "missing.toml",
        )


def test_unknown_log_level_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NEMOTRON_LOG_LEVEL"):
        load_config(
            {
                "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
                "NEMOTRON_LOG_LEVEL": "loud",
            },
            path=tmp_path / "missing.toml",
        )


def test_missing_base_url_names_the_env_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"NEMOTRON_BASE_URL"):
        load_config({}, path=tmp_path / "missing.toml")


def test_dotenv_file_supplies_the_base_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NEMOTRON_BASE_URL", raising=False)
    (tmp_path / ".env").write_text(
        "NEMOTRON_BASE_URL=http://10.1.2.3:8010/v1\n",
        encoding="utf-8",
    )

    config = load_config(path=tmp_path / "missing.toml")

    assert config.base_url == "http://10.1.2.3:8010/v1"


def test_process_environment_overrides_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEMOTRON_BASE_URL", "http://127.0.0.1:8010/v1")
    (tmp_path / ".env").write_text(
        "NEMOTRON_BASE_URL=http://127.0.0.1:9000/v1\n",
        encoding="utf-8",
    )

    config = load_config(path=tmp_path / "missing.toml")

    assert config.base_url == "http://127.0.0.1:8010/v1"


def test_base_url_trailing_slash_is_removed() -> None:
    config = load_config(
        {
            "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1/",
            "NEMOTRON_MODEL": "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4",
        }
    )

    assert config.base_url == "http://127.0.0.1:8010/v1"


def test_unset_path_reads_the_user_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    folder = tmp_path / "nemo-transcribe-mcp"
    folder.mkdir()
    (folder / "config.toml").write_text(
        'base_url = "http://10.0.0.8:8010/v1"\n',
        encoding="utf-8",
    )

    config = load_config({})

    assert config.base_url == "http://10.0.0.8:8010/v1"


def test_transport_defaults_to_stdio(tmp_path: Path) -> None:
    config = load_config(
        {"NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1"},
        path=tmp_path / "missing.toml",
    )

    assert config.transport == "stdio"
    assert config.mcp_port == 8080
    assert config.mcp_auth_token == ""


def test_http_transport_requires_a_token(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="MCP_AUTH_TOKEN"):
        load_config(
            {
                "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
                "MCP_TRANSPORT": "http",
            },
            path=tmp_path / "missing.toml",
        )


def test_http_transport_accepts_a_token_and_port(tmp_path: Path) -> None:
    config = load_config(
        {
            "NEMOTRON_BASE_URL": "http://host.docker.internal:8010/v1",
            "MCP_TRANSPORT": "http",
            "MCP_AUTH_TOKEN": "secret",
            "MCP_HOST": "0.0.0.0",
            "MCP_PORT": "8080",
            "WORK_ROOT": "/data/work",
        },
        path=tmp_path / "missing.toml",
    )

    assert config.transport == "http"
    assert config.mcp_auth_token == "secret"
    assert config.mcp_host == "0.0.0.0"
    assert config.mcp_port == 8080
    assert config.work_root == "/data/work"


def test_bad_mcp_port_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="MCP_PORT"):
        load_config(
            {
                "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
                "MCP_PORT": "nope",
            },
            path=tmp_path / "missing.toml",
        )


def test_audio_root_defaults_to_blank(tmp_path: Path) -> None:
    config = load_config(
        {"NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1"},
        path=tmp_path / "missing.toml",
    )

    assert config.audio_root == ""


def test_audio_root_loads_from_environment(tmp_path: Path) -> None:
    config = load_config(
        {
            "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
            "AUDIO_ROOT": "/data/audio",
        },
        path=tmp_path / "missing.toml",
    )

    assert config.audio_root == "/data/audio"


def test_max_concurrency_defaults_to_one(tmp_path: Path) -> None:
    config = load_config(
        {"NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1"},
        path=tmp_path / "missing.toml",
    )

    assert config.max_concurrency == 1


def test_max_concurrency_loads_from_env_and_overrides_config_toml(tmp_path: Path) -> None:
    saved = tmp_path / "config.toml"
    saved.write_text(
        'base_url = "http://127.0.0.1:8010/v1"\nmax_concurrency = 2\n',
        encoding="utf-8",
    )

    from_file = load_config({}, path=saved)
    assert from_file.max_concurrency == 2

    from_env = load_config({"NEMOTRON_MAX_CONCURRENCY": "4"}, path=saved)
    assert from_env.max_concurrency == 4


def test_max_concurrency_accepts_string_and_blank_in_config_toml(tmp_path: Path) -> None:
    saved = tmp_path / "config.toml"
    saved.write_text(
        'base_url = "http://127.0.0.1:8010/v1"\nmax_concurrency = "3"\n',
        encoding="utf-8",
    )
    assert load_config({}, path=saved).max_concurrency == 3

    saved.write_text(
        'base_url = "http://127.0.0.1:8010/v1"\nmax_concurrency = ""\n',
        encoding="utf-8",
    )
    assert load_config({}, path=saved).max_concurrency == 1


@pytest.mark.parametrize("raw", ["0", "-2", "nope", "1.5"])
def test_invalid_env_max_concurrency_is_rejected(tmp_path: Path, raw: str) -> None:
    with pytest.raises(ValueError, match="NEMOTRON_MAX_CONCURRENCY"):
        load_config(
            {
                "NEMOTRON_BASE_URL": "http://127.0.0.1:8010/v1",
                "NEMOTRON_MAX_CONCURRENCY": raw,
            },
            path=tmp_path / "missing.toml",
        )


@pytest.mark.parametrize(
    "toml_line",
    [
        "max_concurrency = 0",
        "max_concurrency = -1",
        "max_concurrency = true",
        "max_concurrency = 2.5",
    ],
)
def test_invalid_toml_max_concurrency_is_rejected(tmp_path: Path, toml_line: str) -> None:
    saved = tmp_path / "config.toml"
    saved.write_text(
        f'base_url = "http://127.0.0.1:8010/v1"\n{toml_line}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="NEMOTRON_MAX_CONCURRENCY"):
        load_config({}, path=saved)
