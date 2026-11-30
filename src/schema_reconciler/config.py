from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str) -> list[str] | None:
    raw = os.getenv(name, "").strip()
    return [p.strip() for p in raw.split(",") if p.strip()] or None


@dataclass
class Settings:
    """Runtime settings. Everything that can change an answer is explicit here."""

    api_key: str | None = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY") or None)
    model: str = field(default_factory=lambda: os.getenv("RECONCILER_MODEL", "typesafe/jev-1.13"))
    seed: int = field(default_factory=lambda: int(os.getenv("RECONCILER_SEED", "42")))
    provider_order: list[str] | None = field(default_factory=lambda: _env_list("RECONCILER_PROVIDER"))
    base_url: str = field(default_factory=lambda: os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
    cache_dir: Path = field(default_factory=lambda: Path(os.getenv("RECONCILER_CACHE", ".reconciler_lock")))
    offline: bool = field(default_factory=lambda: _env_bool("RECONCILER_OFFLINE", False))
    send_samples: bool = field(default_factory=lambda: _env_bool("RECONCILER_SEND_SAMPLES", True))
    # Chat LLMs only: OpenRouter reasoning effort (minimal|low|medium|high); None = model default
    reasoning_effort: str | None = field(default_factory=lambda: os.getenv("RECONCILER_REASONING") or None)

    # Matching thresholds
    auto_accept: float = 0.85  # rule score needed to map without the LLM
    margin: float = 0.10  # lead over the runner-up needed to auto-accept
    suggest: float = 0.50  # below this, no suggestion is recorded
    llm_min_confidence: float = 0.5
    top_k: int = 6  # candidate fields offered to the LLM per column
    sample_size: int = 8
    llm_batch: int = 20  # columns per LLM call

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
