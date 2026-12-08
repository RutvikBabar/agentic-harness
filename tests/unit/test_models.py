from __future__ import annotations

from pathlib import Path

import pytest
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from harness.models import build_model_kwargs, get_model
from harness.settings import ConfigError, ModelProfile, Settings


def test_ollama_kwargs_include_context_and_reasoning() -> None:
    profile = ModelProfile(
        provider="ollama",
        model="qwen3:8b",
        base_url="http://localhost:11434",
        num_ctx=16384,
        reasoning=False,
    )
    assert build_model_kwargs(profile) == {
        "model": "qwen3:8b",
        "model_provider": "ollama",
        "temperature": 0.0,
        "base_url": "http://localhost:11434",
        "num_ctx": 16384,
        "reasoning": False,
    }


def test_openai_compat_kwargs_carry_api_key_but_not_ollama_options() -> None:
    profile = ModelProfile(
        provider="openai",
        model="local",
        base_url="http://localhost:8080/v1",
        api_key="local",
        num_ctx=8192,
    )
    kwargs = build_model_kwargs(profile)
    assert kwargs["api_key"] == "local"
    assert kwargs["base_url"] == "http://localhost:8080/v1"
    assert "num_ctx" not in kwargs
    assert "reasoning" not in kwargs


def test_placeholder_model_is_rejected() -> None:
    with pytest.raises(ConfigError, match="CHANGE_ME"):
        build_model_kwargs(ModelProfile(provider="anthropic", model="CHANGE_ME"))


def test_default_profile_builds_an_ollama_model(settings: Settings) -> None:
    model = get_model(settings=settings)
    assert isinstance(model, ChatOllama)
    assert model.model == "qwen3:8b"
    assert model.base_url == "http://localhost:11434"
    assert model.num_ctx == 16384


def test_named_profile_builds_an_openai_compatible_model(settings: Settings) -> None:
    model = get_model("local_openai_compat", settings)
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "local"
    assert str(model.openai_api_base) == "http://localhost:8080/v1"


def test_env_var_swaps_the_model_class(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 1 acceptance: swapping the profile via the environment changes the model."""
    from harness.settings import get_settings

    assert isinstance(get_model(settings=get_settings()), ChatOllama)
    monkeypatch.setenv("HARNESS_MODEL_PROFILE", "local_openai_compat")
    assert isinstance(get_model(settings=get_settings()), ChatOpenAI)


def test_hosted_placeholder_profile_fails_clearly(settings: Settings) -> None:
    with pytest.raises(ConfigError, match="placeholder"):
        get_model("hosted", settings)
