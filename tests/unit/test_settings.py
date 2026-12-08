from __future__ import annotations

from pathlib import Path

import pytest

from harness.settings import (
    ConfigError,
    find_project_root,
    get_settings,
    load_models_config,
    load_yaml,
    resolve_profile,
)


def test_root_comes_from_harness_home(project: Path) -> None:
    assert find_project_root() == project.resolve()


def test_root_found_by_walking_up(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARNESS_HOME")
    nested = project / "a" / "b"
    nested.mkdir(parents=True)
    assert find_project_root(nested) == project.resolve()


def test_default_paths_are_under_root(project: Path) -> None:
    settings = get_settings()
    assert settings.config_dir == project.resolve() / "config"
    assert settings.vault_dir == project.resolve() / "vault"
    assert settings.docs_dir == project.resolve() / "docs"


def test_models_config_loads_all_profiles(project: Path) -> None:
    config = load_models_config(get_settings())
    assert config.active == "local_default"
    assert set(config.profiles) == {"local_default", "local_openai_compat", "hosted"}
    assert config.profiles["local_default"].num_ctx == 16384


def test_active_profile_is_the_default(project: Path) -> None:
    name, profile = resolve_profile(get_settings())
    assert name == "local_default"
    assert profile.provider == "ollama"


def test_env_var_swaps_profile(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARNESS_MODEL_PROFILE", "local_openai_compat")
    name, profile = resolve_profile(get_settings())
    assert name == "local_openai_compat"
    assert profile.provider == "openai"


def test_explicit_override_beats_env_var(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARNESS_MODEL_PROFILE", "local_openai_compat")
    name, _ = resolve_profile(get_settings(), "local_default")
    assert name == "local_default"


def test_dotenv_file_is_read(project: Path) -> None:
    (project / ".env").write_text(
        "HARNESS_MODEL_PROFILE=local_openai_compat\nVAULT_PATH=/somewhere/vault\n",
        encoding="utf-8",
    )
    settings = get_settings()
    assert settings.model_profile == "local_openai_compat"
    assert settings.vault_dir == Path("/somewhere/vault")


def test_blank_values_in_dotenv_mean_default(project: Path) -> None:
    # This is exactly what a fresh copy of .env.example contains.
    (project / ".env").write_text(
        "HARNESS_MODEL_PROFILE=\nVAULT_PATH=\nDOCS_PATH=\n", encoding="utf-8"
    )
    settings = get_settings()
    assert settings.model_profile is None
    assert settings.vault_dir == project.resolve() / "vault"
    assert resolve_profile(settings)[0] == "local_default"


def test_unknown_profile_is_a_clear_error(project: Path) -> None:
    with pytest.raises(ConfigError, match="Unknown model profile 'nope'"):
        resolve_profile(get_settings(), "nope")


def test_missing_config_file_is_a_clear_error(project: Path) -> None:
    (project / "config" / "models.yaml").unlink()
    with pytest.raises(ConfigError, match="not found"):
        load_models_config(get_settings())


def test_invalid_yaml_is_a_clear_error(project: Path) -> None:
    bad = project / "config" / "bad.yaml"
    bad.write_text("a: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_yaml(bad)


def test_models_config_missing_fields_is_a_clear_error(project: Path) -> None:
    (project / "config" / "models.yaml").write_text("profiles: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid model config"):
        load_models_config(get_settings())
