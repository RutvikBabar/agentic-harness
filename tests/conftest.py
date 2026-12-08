"""Shared fixtures. Every test runs against a throwaway project folder, never the real one."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.settings import Settings, get_settings

MODELS_YAML = """\
active: local_default
profiles:
  local_default: {provider: ollama, model: "qwen3:8b", base_url: "http://localhost:11434",
                  temperature: 0, num_ctx: 16384, reasoning: false}
  local_openai_compat: {provider: openai, model: "local", base_url: "http://localhost:8080/v1",
                        api_key: "local", temperature: 0}
  hosted: {provider: "anthropic", model: "CHANGE_ME", temperature: 0}
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A minimal project folder, selected through HARNESS_HOME, with a clean environment."""
    config = tmp_path / "config"
    (config / "prompts").mkdir(parents=True)
    (config / "models.yaml").write_text(MODELS_YAML, encoding="utf-8")
    (config / "servers.yaml").write_text("servers: {}\n", encoding="utf-8")
    (config / "policy.yaml").write_text(
        "default_mode: read_only\nservers:\n  memory:\n    allow: ['*']\n"
        "  docs:\n    allow: ['*']\n",
        encoding="utf-8",
    )
    (config / "prompts" / "system.md").write_text("You are a test assistant.\n", encoding="utf-8")
    monkeypatch.setenv("HARNESS_HOME", str(tmp_path))
    for name in ("HARNESS_MODEL_PROFILE", "VAULT_PATH", "DOCS_PATH", "HARNESS_LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.fixture
def settings(project: Path) -> Settings:
    return get_settings()
