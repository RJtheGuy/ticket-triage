"""All configuration in one place, loaded once.

Three layers, each overriding the previous one:
1. models.yaml          which model each task uses (shared, versioned)
2. domain/<pack>/       rules and data of one ticket office (shared, versioned)
3. environment / .env   machine-specific values: hosts, paths, quick overrides
"""
import json
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _path(env: str, default: str) -> Path:
    p = Path(os.getenv(env, default))
    return p if p.is_absolute() else BACKEND_DIR / p


@dataclass(frozen=True)
class Settings:
    domain_dir: Path = field(default_factory=lambda: _path("DOMAIN_DIR", "domain/it_helpdesk"))
    models_file: Path = field(default_factory=lambda: _path("MODELS_FILE", "models.yaml"))
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "90"))
    # Quick overrides of models.yaml, handy for tests and experiments.
    encoder_override: str | None = os.getenv("ENCODER") or None
    llm_enabled_override: str | None = os.getenv("LLM_ENABLED") or None
    llm_model_override: str | None = os.getenv("OLLAMA_MODEL") or None


settings = Settings()


@lru_cache(maxsize=1)
def models() -> dict:
    cfg = yaml.safe_load(settings.models_file.read_text(encoding="utf-8"))
    if settings.encoder_override:
        cfg["encoder"] = settings.encoder_override
    if settings.llm_enabled_override is not None:
        cfg["llm"]["enabled"] = settings.llm_enabled_override.lower() in {"1", "true", "yes", "on"}
    if settings.llm_model_override:
        cfg["llm"]["model"] = settings.llm_model_override
    return cfg


@lru_cache(maxsize=1)
def domain() -> dict:
    return yaml.safe_load((settings.domain_dir / "domain.yaml").read_text(encoding="utf-8"))


def domain_data(name: str) -> list[dict]:
    """One of the JSON files of the domain pack, e.g. domain_data("labels")."""
    path = settings.domain_dir / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
