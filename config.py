"""Настройки запуска и чтение переменных окружения."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv

LOG = logging.getLogger(__name__)
Number = TypeVar("Number", int, float)


class ConfigError(ValueError):
    """Ошибка конфигурации запуска."""


@dataclass(frozen=True)
class Config:
    """Настройки API, бюджета и локальных файлов."""

    gemini_key: str = field(default="", repr=False)
    tavily_key: str = field(default="", repr=False)
    manager_model: str = "gemini-3.5-flash-lite"
    research_model: str = "gemini-3.5-flash-lite"
    editor_model: str = "gemini-3.5-flash-lite"
    fallback_models: tuple[str, ...] = ("gemini-3.1-flash-lite",)
    max_iterations: int = 3
    queries_per_iteration: int = 5
    tavily_max_results: int = 5
    search_depth: str = "advanced"
    max_tavily_calls_per_run: int = 15
    max_chars_per_source: int = 6000
    evidence_chars_per_source: int = 2500
    max_evidence_chars: int = 60000
    llm_min_interval_sec: float = 4.0
    llm_max_retries: int = 5
    request_timeout: float = 60.0
    http_timeout: float = 15.0
    output_dir: Path = Path("output")
    log_file: Path = Path("analytics.log")
    mock_mode: bool = False


def _number(key: str, default: Number, minimum: Number, maximum: Number) -> Number:
    raw = os.getenv(key, str(default))
    try:
        value = type(default)(raw)
        if math.isfinite(value) and minimum <= value <= maximum:
            return value
    except (ValueError, OverflowError):
        LOG.debug("Некорректное число в %s", key)
    LOG.warning("%s вне допустимого диапазона, используется %s", key, default)
    return default


def load_config(*, mock: bool = False) -> Config:
    """Читает .env и проверяет настройки.

    Args:
        mock: Принудительно включить офлайн-режим.

    Returns:
        Проверенная конфигурация.

    Raises:
        ConfigError: Неверный режим поиска или отсутствуют ключи.
    """
    load_dotenv(Path.cwd() / ".env")
    defaults = Config()
    mock_mode = mock or os.getenv("MOCK_MODE", "").strip().casefold() in {"true", "1", "yes"}
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not mock_mode and not (gemini_key and tavily_key):
        raise ConfigError("Укажите GEMINI_API_KEY и TAVILY_API_KEY в .env или запустите --mock.")
    depth = os.getenv("TAVILY_SEARCH_DEPTH", defaults.search_depth).strip().lower()
    if depth not in {"basic", "advanced"}:
        raise ConfigError("TAVILY_SEARCH_DEPTH должен быть basic или advanced.")
    return Config(
        gemini_key=gemini_key,
        tavily_key=tavily_key,
        manager_model=os.getenv("MANAGER_MODEL", "").strip() or defaults.manager_model,
        research_model=os.getenv("RESEARCH_MODEL", "").strip() or defaults.research_model,
        editor_model=os.getenv("EDITOR_MODEL", "").strip() or defaults.editor_model,
        fallback_models=tuple(
            part.strip() for part in os.getenv(
                "FALLBACK_MODELS", ",".join(defaults.fallback_models)
            ).split(",") if part.strip()
        ),
        max_iterations=_number("MAX_ITERATIONS", 3, 1, 15),
        queries_per_iteration=_number("QUERIES_PER_ITERATION", 5, 1, 5),
        tavily_max_results=_number("TAVILY_MAX_RESULTS", 5, 1, 20),
        search_depth=depth,
        max_tavily_calls_per_run=_number("MAX_TAVILY_CALLS_PER_RUN", 15, 1, 15),
        max_chars_per_source=_number("MAX_CHARS_PER_SOURCE", 6000, 300, 100000),
        evidence_chars_per_source=_number("EVIDENCE_CHARS_PER_SOURCE", 2500, 100, 10000),
        max_evidence_chars=_number("MAX_EVIDENCE_CHARS", 60000, 1000, 200000),
        llm_min_interval_sec=_number("LLM_MIN_INTERVAL_SEC", 4.0, 0.0, 300.0),
        llm_max_retries=_number("LLM_MAX_RETRIES", 5, 1, 5),
        request_timeout=_number("REQUEST_TIMEOUT", 60.0, 1.0, 300.0),
        http_timeout=_number("HTTP_TIMEOUT", 15.0, 1.0, 60.0),
        output_dir=Path(os.getenv("OUTPUT_DIR", "") or defaults.output_dir),
        log_file=Path(os.getenv("LOG_FILE", "") or defaults.log_file),
        mock_mode=mock_mode,
    )
