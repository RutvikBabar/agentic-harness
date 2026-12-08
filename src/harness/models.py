"""Model factory: turns a profile from config/models.yaml into a LangChain chat model.

The rest of the code never names a provider; switching models is a config change only.
"""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from harness.settings import ConfigError, ModelProfile, Settings, get_settings, resolve_profile

PLACEHOLDER_MODEL = "CHANGE_ME"


def build_model_kwargs(profile: ModelProfile) -> dict[str, Any]:
    """Arguments for `init_chat_model`, limited to what each provider understands."""
    if profile.model == PLACEHOLDER_MODEL:
        raise ConfigError(
            f"Model profile for provider '{profile.provider}' still has the placeholder "
            f"model '{PLACEHOLDER_MODEL}'. Set a real model id in config/models.yaml."
        )
    kwargs: dict[str, Any] = {
        "model": profile.model,
        "model_provider": profile.provider,
        "temperature": profile.temperature,
    }
    if profile.base_url:
        kwargs["base_url"] = profile.base_url
    if profile.provider == "ollama":
        if profile.num_ctx is not None:
            kwargs["num_ctx"] = profile.num_ctx
        if profile.reasoning is not None:
            kwargs["reasoning"] = profile.reasoning
    elif profile.api_key:
        kwargs["api_key"] = profile.api_key
    return kwargs


def get_model(profile_name: str | None = None, settings: Settings | None = None) -> BaseChatModel:
    """Return the chat model for the given (or active) profile."""
    settings = settings or get_settings()
    _, profile = resolve_profile(settings, profile_name)
    kwargs = build_model_kwargs(profile)
    try:
        model: BaseChatModel = init_chat_model(**kwargs)
        return model
    except ImportError as exc:
        raise ConfigError(
            f"Provider '{profile.provider}' needs an extra package: {exc}. "
            "For the hosted profile run: uv sync --extra hosted"
        ) from exc
