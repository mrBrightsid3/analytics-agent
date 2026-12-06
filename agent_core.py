"""Поиск, реестр доказательств, оценка покрытия и синтез."""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from ipaddress import ip_address
from time import monotonic, sleep
from typing import Protocol
from urllib.parse import urlsplit

import requests
from tavily import TavilyClient

from config import Config
from llm_client import LLMBlockedError, LLMClient, LLMError, Role, structured
from manager import ManagerResult, SearchQuery, Topic
from utils import clean_html, normalize_url, strip_fences, truncate, xml_text

LOG = logging.getLogger(__name__)
MAX_PAGE_BYTES = 2 * 1024 * 1024
PUBLISHERS = (
    "who.int", "un.org", "unesco.org", "unicef.org", "worldbank.org", "oecd.org",
    "europa.eu", "gov.ua", "prozorro.gov.ua",
)


class SearchError(RuntimeError):
    """Поиск завершился с ошибкой или не вернул пригодных источников."""


class SearchClient(Protocol):
    """Интерфейс поискового провайдера и офлайн-адаптера."""

    def search(self, query: str, *, search_depth: str, max_results: int) -> object:
        """Возвращает объект поисковой выдачи."""
        raise SearchError("Для поиска нужен конкретный клиент.")


@dataclass(frozen=True)
class Source:
    """Источник с постоянным номером и сохранённым поисковым контекстом."""

    id: int
    title: str
    url: str
    snippet: str
    content: str
    query: str
    lang: str
    domain: str
    score: float
    published: str | None
    retrieved_at: str


@dataclass
class ResearchState:
    """Данные одного запуска, доступные для сохранения при прерывании."""

    tz: str
    neutral_topic: str
    sources: dict[int, Source] = field(default_factory=dict)
    seen_urls: set[str] = field(default_factory=set)
    used_queries: list[str] = field(default_factory=list)
    iteration: int = 0
    reflections: list[dict] = field(default_factory=list)
    tavily_calls: int = 0
    tavily_credits: int = 0


PLANNER_SYSTEM_PROMPT = """
Выбери поисковые формулировки из переданного каталога по числовым ID. Покрой ключевые
вопросы, предпочитай первоисточники и выбирай запросы на разных доступных языках.
В следующих итерациях закрой указанные пробелы. Соблюдай указанный лимит и включи
русский, английский и язык региона, если позволяют каталог и лимит.
Формат JSON: {"focus":"строка","query_ids":[1,2,3]}.
"""
REFLECTOR_SYSTEM_PROMPT = """
Проверь, какие подвопросы подтверждены переданными пронумерованными выдержками.
Для ключевых выводов ищи первичную документацию и два независимых источника. Учитывай
передруки, несопоставимые определения и расхождения. Если данных по ключевым вопросам
достаточно, можно завершить поиск и перечислить второстепенные пробелы.
Выбирай next_query_ids только из переданных оставшихся ID.
Формат JSON: {"is_sufficient":false,"coverage_score":0,"covered_subquestions":[],
"uncovered_subquestions":[],"missing_info":"строка","conflicts":[],
"evidence_quality_notes":"строка","next_query_ids":[]}. Шкала покрытия от 0 до 100.
"""
SYNTHESIZER_SYSTEM_PROMPT = """
Напиши русскоязычную аналитическую справку по теме и ТЗ. Используй только пронумерованные
выдержки, которые подтверждают соответствующие факты, числа, даты, цитаты и оценки.
Укажи [N] после каждого такого утверждения, до трёх ссылок на утверждение. Различай
первичные документы, дела, расследования и оценки. Не устанавливай виновность и
приписывай каждое обвинение конкретному источнику и статусу дела. Покажи значимые
разногласия, периоды, единицы измерения и ограничения. Ключевые числа выделяй **жирным**.
Структура: заголовок темы, ## Контекст и постановка вопроса, 3–5 тематических разделов,
## Противоречия и пробелы в данных. Целевой объём 1200–2000 слов, соразмерно доказательствам.
Только Markdown: заголовки, абзацы, списки, **жирный**, *курсив*, [N].
URL и библиографию добавляет программа. Не вставляй их в ответ.
"""


class TavilySearch:
    """Адаптер Tavily с фиксированной глубиной и лимитом результатов."""

    def __init__(self, config: Config) -> None:
        self.timeout = config.request_timeout
        self.client = TavilyClient(api_key=config.tavily_key)

    def search(self, query: str, *, search_depth: str, max_results: int) -> object:
        """Ищет источники без автоматического изменения тарифа запроса."""
        return self.client.search(
            query=query, search_depth=search_depth, max_results=max_results,
            include_raw_content=False, topic="general", auto_parameters=False,
            timeout=self.timeout,
        )


def _domain_allowed(host: str) -> bool:
    try:
        ip_address(host)
    except ValueError:
        return bool(re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", host)) and not host.endswith(
            (".localhost", ".local", ".internal", ".invalid", ".test")
        )
    return False


def _official(host: str) -> bool:
    return any(host == suffix or host.endswith("." + suffix) for suffix in PUBLISHERS)


def _trimmed(value: object, limit: int) -> str:
    return truncate(" ".join(xml_text(value).split()), limit) if isinstance(value, str) else ""


def _score(value: object) -> float:
    if isinstance(value, (int, float)) and 0 <= value <= 1 and math.isfinite(value):
        return float(value)
    return 0.0


def _json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


def _strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _ids(value: object) -> bool:
    return isinstance(value, list) and all(type(item) is int for item in value)


def _reflection_valid(data: dict) -> bool:
    score = data.get("coverage_score")
    return (
        type(data.get("is_sufficient")) is bool
        and type(score) in {int, float} and 0 <= score <= 100
        and all(_strings(data.get(key)) for key in
                ("covered_subquestions", "uncovered_subquestions", "conflicts"))
        and all(isinstance(data.get(key), str) for key in
                ("missing_info", "evidence_quality_notes"))
        and _ids(data.get("next_query_ids"))
    )


class ResearchAgent:
    """Управляет фиксированным каталогом запросов и бюджетом одного исследования."""

    def __init__(
        self, config: Config, llm: LLMClient, search: SearchClient, *,
        topic: Topic, manager: ManagerResult,
    ) -> None:
        self.config = config
        self.llm = llm
        self.search = search
        self.topic = topic
        self.manager = manager
        self.state = ResearchState(manager.tz, manager.neutral_topic)
        self._last_download: float | None = None

    def _catalog(self) -> dict[int, SearchQuery]:
        used = set(self.state.used_queries)
        return {index: item for index, item in enumerate(self.topic.queries, 1)
                if item.query not in used}

    def _choose(
        self, catalog: dict[int, SearchQuery], proposed: list[int],
    ) -> list[SearchQuery]:
        remaining = self.config.max_tavily_calls_per_run - self.state.tavily_calls
        size = min(self.config.queries_per_iteration, remaining, len(catalog))
        ranked = [index for index in dict.fromkeys([*proposed, *catalog]) if index in catalog]
        first_per_language = {}
        for index in ranked:
            first_per_language.setdefault(catalog[index].lang, index)
        chosen = dict.fromkeys([*first_per_language.values(), *ranked])
        return [catalog[index] for index in list(chosen)[:size]]

    def _plan(self, catalog: dict[int, SearchQuery], notes: dict) -> list[SearchQuery]:
        suggested = notes.get("next_query_ids", [])
        if suggested and any(index in catalog for index in suggested):
            return self._choose(catalog, suggested)
        payload = {
            "tz": self.state.tz, "iteration": self.state.iteration,
            "domains": Counter(item.domain for item in self.state.sources.values()),
            "used_queries": self.state.used_queries, "previous_reflection": notes,
            "limit": self.config.queries_per_iteration,
            "catalog": {index: asdict(query) for index, query in catalog.items()},
        }
        try:
            plan = structured(
                self.llm, Role.PLANNER, PLANNER_SYSTEM_PROMPT, _json(payload),
                lambda data: isinstance(data.get("focus"), str)
                and _ids(data.get("query_ids")) and bool(data["query_ids"])
                and all(index in catalog for index in data["query_ids"]),
            )
        except LLMBlockedError:
            raise
        except LLMError:
            LOG.warning("Планировщик недоступен, используется порядок каталога", exc_info=True)
            plan = None
        return self._choose(catalog, plan["query_ids"] if plan else [])

    def _download(self, url: str, domain: str) -> str:
        if self.config.mock_mode or not _official(domain):
            return ""
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.port is not None:
            return ""
        if self._last_download is not None:
            sleep(max(0.0, 0.3 - (monotonic() - self._last_download)))
        self._last_download = monotonic()
        try:
            with requests.get(
                url, stream=True, timeout=self.config.http_timeout, allow_redirects=False,
                headers={"User-Agent": "Mozilla/5.0 (compatible; AnalyticsAgent/1.0)"},
            ) as response:
                response.raise_for_status()
                media = response.headers.get("Content-Type", "").partition(";")[0].strip().lower()
                if response.status_code != 200 or media not in {"text/html", "text/plain"}:
                    return ""
                body = bytearray()
                for chunk in response.iter_content(chunk_size=16384):
                    body.extend(chunk)
                    if len(body) > MAX_PAGE_BYTES:
                        return ""
                    if monotonic() - self._last_download > self.config.http_timeout:
                        return ""
                charset = response.encoding or "utf-8"
                text = body.decode(charset, errors="replace")
                if media == "text/html":
                    return clean_html(text)
                return " ".join(xml_text(text).split())
        except (requests.RequestException, LookupError, ValueError):
            LOG.info("Полный текст недоступен для %s", domain, exc_info=True)
            return ""

    def _register(self, result: dict, query: SearchQuery) -> None:
        raw_url = result.get("url")
        if not isinstance(raw_url, str) or len(raw_url) > 2048:
            return
        canonical = normalize_url(raw_url)
        if not canonical or canonical in self.state.seen_urls:
            return
        parts = urlsplit(canonical)
        domain = parts.hostname or ""
        if not _domain_allowed(domain) or parts.port is not None:
            return
        snippet = _trimmed(result.get("content"), self.config.max_chars_per_source)
        full = self._download(raw_url.strip(), domain)
        content = full if len(full) >= 500 or not snippet else snippet
        if not content:
            return
        index = len(self.state.sources) + 1
        self.state.sources[index] = Source(
            id=index, title=_trimmed(result.get("title"), 250) or domain, url=raw_url.strip(),
            snippet=snippet, content=truncate(content, self.config.max_chars_per_source),
            query=query.query, lang=query.lang, domain=domain, score=_score(result.get("score")),
            published=_trimmed(result.get("published_date"), 80) or None,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
        )
        self.state.seen_urls.add(canonical)
        LOG.info("Зарегистрирован источник [%d] %s", index, domain)

    def _search(self, query: SearchQuery) -> None:
        self.state.used_queries.append(query.query)
        self.state.tavily_calls += 1
        self.state.tavily_credits += 2 if self.config.search_depth == "advanced" else 1
        try:
            data = self.search.search(
                query.query, search_depth=self.config.search_depth,
                max_results=self.config.tavily_max_results,
            )
        except Exception:
            LOG.warning("Ошибка поиска для «%s», оценка кредитов %d", query.query,
                        self.state.tavily_credits, exc_info=True)
            return
        rows = data.get("results") if isinstance(data, dict) else getattr(data, "results", None)
        if not isinstance(rows, (list, tuple)) or not rows:
            LOG.warning("Пустая выдача для «%s», оценка кредитов %d",
                        query.query, self.state.tavily_credits)
            return
        for row in rows[:self.config.tavily_max_results]:
            if isinstance(row, dict):
                self._register(row, query)
        LOG.info("Поиск «%s»: результатов %d, оценка кредитов %d", query.query, len(rows),
                 self.state.tavily_credits)

    def evidence_digest(self) -> str:
        """Формирует пронумерованные выдержки в пределах общего бюджета."""
        counts = Counter(item.domain for item in self.state.sources.values())
        ranked = sorted(
            self.state.sources.values(),
            key=lambda item: (_official(item.domain), item.score, -counts[item.domain],
                              item.published or "", -item.id), reverse=True,
        )
        remaining = self.config.max_evidence_chars
        blocks = []
        omitted = False
        for item in ranked:
            header = (f"[{item.id}] {item.title} — {item.domain} "
                      f"({item.published or 'дата не указана'}, язык запроса {item.lang})\n"
                      f"URL: {item.url}\nТекст: ")
            available = remaining - len(header) - 2
            if available < 100:
                omitted = True
                continue
            reserve = min(300, len(item.content)) * (len(ranked) - len(blocks) - 1)
            limit = min(self.config.evidence_chars_per_source, max(300, available - reserve))
            preview = truncate(item.content, min(available, limit))
            block = header + preview + "\n\n"
            remaining -= len(block)
            blocks.append(block)
            omitted |= len(preview) < len(item.content)
        if omitted:
            LOG.info("Дайджест сокращён до %d символов", self.config.max_evidence_chars - remaining)
        return "".join(blocks)

    def _reflect(self) -> dict:
        payload = {
            "tz": self.state.tz, "subquestions": self.manager.subquestions,
            "evidence": self.evidence_digest(),
            "remaining_catalog": {key: asdict(value) for key, value in self._catalog().items()},
        }
        try:
            result = structured(
                self.llm, Role.REFLECTOR, REFLECTOR_SYSTEM_PROMPT,
                _json(payload), _reflection_valid,
            )
        except LLMBlockedError:
            raise
        except LLMError:
            LOG.warning("Оценка доказательств недоступна", exc_info=True)
            result = None
        if result is None:
            LOG.warning("Покрытие вопросов не подтверждено автоматической оценкой")
            return {
                "is_sufficient": True, "coverage_score": 0, "next_query_ids": [],
                "missing_info": "Автоматическая оценка полноты не получена.",
            }
        result["is_sufficient"] = result["is_sufficient"] and (
            len({item.domain for item in self.state.sources.values()}) >= 2
        )
        return result

    def run(self) -> str:
        """Выполняет итеративный поиск и возвращает черновик с реестровыми ссылками.

        Raises:
            SearchError: Пригодные источники отсутствуют.
        """
        notes: dict = {}
        for iteration in range(1, self.config.max_iterations + 1):
            catalog = self._catalog()
            if not catalog or self.state.tavily_calls >= self.config.max_tavily_calls_per_run:
                break
            self.state.iteration = iteration
            for query in self._plan(catalog, notes):
                self._search(query)
            if self.state.tavily_calls >= self.config.max_tavily_calls_per_run:
                LOG.warning("Поисковый бюджет исчерпан, переход к синтезу")
                break
            if self.state.sources:
                notes = self._reflect()
                self.state.reflections.append(notes)
                LOG.info("Итерация %d, покрытие %s%%: %s", iteration,
                         notes["coverage_score"], notes["missing_info"])
                if notes["is_sufficient"]:
                    break
        if not self.state.sources:
            raise SearchError("Не удалось собрать источники. Проверьте Tavily и журнал.")
        if self.state.iteration == self.config.max_iterations:
            LOG.info("Достигнут заданный предел итераций")
        payload = _json({
            "topic": self.state.neutral_topic, "tz": self.state.tz,
            "evidence": self.evidence_digest(), "reflection": notes,
        })
        return strip_fences(self.llm.generate(Role.SYNTHESIZER, SYNTHESIZER_SYSTEM_PROMPT, payload))
