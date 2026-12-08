"""Settings: environment (.env) plus the YAML files under config/."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """A configuration file or value is missing or invalid."""


def find_project_root(start: Path | None = None) -> Path:
    """Locate the folder that holds config/models.yaml.

    Order: HARNESS_HOME, then the current folder and its parents, then the checkout
    this package was installed from.
    """
    env = os.environ.get("HARNESS_HOME")
    if env:
        return Path(env).resolve()
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "config" / "models.yaml").is_file():
            return candidate
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Values that come from the environment or .env. Secrets live only here."""

    model_config = SettingsConfigDict(env_prefix="HARNESS_", extra="ignore")

    root: Path = Field(default_factory=find_project_root)
    model_profile: str | None = None
    vault_path: Path | None = Field(
        default=None, validation_alias=AliasChoices("VAULT_PATH", "HARNESS_VAULT_PATH")
    )
    docs_path: Path | None = Field(
        default=None, validation_alias=AliasChoices("DOCS_PATH", "HARNESS_DOCS_PATH")
    )
    log_level: str = "WARNING"
    reflect: bool = True  # HARNESS_REFLECT=false turns off automatic memory saving

    @field_validator("model_profile", "vault_path", "docs_path", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: Any) -> Any:
        # `.env.example` ships these keys empty; an empty value means "use the default".
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def vault_dir(self) -> Path:
        return self.vault_path or self.root / "vault"

    @property
    def docs_dir(self) -> Path:
        return self.docs_path or self.root / "docs"


def get_settings(root: Path | None = None) -> Settings:
    """Build settings, reading `<root>/.env` if it exists."""
    resolved = (root or find_project_root()).resolve()
    return Settings(root=resolved, _env_file=resolved / ".env")  # type: ignore[call-arg]


class ModelProfile(BaseModel):
    """One entry under `profiles:` in config/models.yaml."""

    provider: str
    model: str
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.0
    num_ctx: int | None = None
    reasoning: bool | None = None


class ModelsConfig(BaseModel):
    active: str
    profiles: dict[str, ModelProfile]


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    return data


def load_models_config(settings: Settings) -> ModelsConfig:
    path = settings.config_dir / "models.yaml"
    try:
        return ModelsConfig.model_validate(load_yaml(path))
    except ValueError as exc:
        raise ConfigError(f"Invalid model config in {path}: {exc}") from exc


def resolve_profile(settings: Settings, override: str | None = None) -> tuple[str, ModelProfile]:
    """Pick the model profile: explicit override > HARNESS_MODEL_PROFILE > `active` in the file."""
    config = load_models_config(settings)
    name = override or settings.model_profile or config.active
    if name not in config.profiles:
        known = ", ".join(sorted(config.profiles))
        raise ConfigError(f"Unknown model profile '{name}'. Known profiles: {known}")
    return name, config.profiles[name]
