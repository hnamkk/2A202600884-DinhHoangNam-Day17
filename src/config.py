from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

from model_provider import ProviderConfig


@dataclass
class LabConfig:
    base_dir: Path
    data_dir: Path
    state_dir: Path
    compact_threshold_tokens: int
    compact_keep_messages: int
    model: ProviderConfig
    judge_model: ProviderConfig
    memory_confidence_threshold: float = 0.75
    memory_decay_days: int = 90


def load_config(base_dir: Path | None = None) -> LabConfig:
    """Loads environment variables and returns a LabConfig."""
    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()

    # Load from .env if present
    dotenv_path = root / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path)
    else:
        load_dotenv()

    # Ensure state directory exists
    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    data_dir = root / "data"

    # Load compact memory settings
    compact_threshold = int(os.getenv("COMPACT_THRESHOLD_TOKENS", "1000"))
    compact_keep = int(os.getenv("COMPACT_KEEP_MESSAGES", "4"))
    memory_confidence_threshold = float(
        os.getenv("MEMORY_CONFIDENCE_THRESHOLD", "0.75")
    )
    memory_decay_days = int(os.getenv("MEMORY_DECAY_DAYS", "90"))

    # Load main model configuration
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    # Sensible defaults for models
    default_models = {
        "openai": "gpt-4o-mini",
        "gemini": "gemini-1.5-flash",
        "anthropic": "claude-3-haiku-20240307",
        "ollama": "llama3",
        "openrouter": "meta-llama/llama-3-8b-instruct:free",
        "custom": "custom-model",
    }

    model_name = os.getenv(
        "LLM_MODEL", default_models.get(provider, "gemini-1.5-flash")
    )
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    timeout_seconds = float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "45"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "1"))

    # API Keys & Base URLs
    api_keys = {
        "openai": os.getenv("OPENAI_API_KEY"),
        "gemini": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        "anthropic": os.getenv("ANTHROPIC_API_KEY"),
        "ollama": None,
        "openrouter": os.getenv("OPENROUTER_API_KEY"),
        "custom": os.getenv("CUSTOM_API_KEY"),
    }

    base_urls = {
        "openai": os.getenv("OPENAI_BASE_URL"),
        "gemini": None,
        "anthropic": None,
        "ollama": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "openrouter": os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        "custom": os.getenv("CUSTOM_BASE_URL"),
    }

    model_config = ProviderConfig(
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        api_key=api_keys.get(provider),
        base_url=base_urls.get(provider),
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )

    # Load judge model configuration
    judge_provider = os.getenv("JUDGE_PROVIDER", "gemini").lower()
    judge_model_name = os.getenv(
        "JUDGE_MODEL", default_models.get(judge_provider, "gemini-1.5-flash")
    )
    judge_temp = float(os.getenv("JUDGE_TEMPERATURE", "0.0"))

    judge_config = ProviderConfig(
        provider=judge_provider,
        model_name=judge_model_name,
        temperature=judge_temp,
        api_key=api_keys.get(judge_provider),
        base_url=base_urls.get(judge_provider),
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )

    return LabConfig(
        base_dir=root,
        data_dir=data_dir,
        state_dir=state_dir,
        compact_threshold_tokens=compact_threshold,
        compact_keep_messages=compact_keep,
        model=model_config,
        judge_model=judge_config,
        memory_confidence_threshold=memory_confidence_threshold,
        memory_decay_days=memory_decay_days,
    )
