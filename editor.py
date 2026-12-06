"""Редактура Markdown, проверка маркеров и построение библиографии."""

from __future__ import annotations

import logging
import re
from urllib.parse import quote

from agent_core import ResearchState, Source
from llm_client import LLMClient, Role
from utils import strip_fences

LOG = logging.getLogger(__name__)
CITATION_RE = re.compile(r"\[([0-9]+)\](?![ \t]*\()")
SOURCES_RE = re.compile(
    r"^[ \t]{0,3}(?:#{1,6}[ \t]*)?(?:🔗[ \t]*)?"
    r"(?:источники?|джерел[ао]?|references|sources)[ \t]*:?[ \t]*#*[ \t]*$",
    re.I | re.M,
)
MODEL_LINK_RE = re.compile(r"\[([^\n]*?)\][ \t]*\((?:https?://|ftp://)[^\n)]+\)", re.I)
URL_RE = re.compile(r"\b(?:https?://|ftp://|www\.)[^\s<>]+", re.I)
EDITOR_SYSTEM_PROMPT = """
Отредактируй русскоязычную справку. Сохрани относящиеся к теме факты, единицы измерения,
атрибуцию и номера [N]. Используй только сведения из черновика и не добавляй имена,
даты, числа, документы, цитаты или URL. Неподтверждённое обозначай как пробел в
доказательствах. Удали повторы. Выдели ключевые цифры **жирным**.
Структура: заголовок темы, ## РЕЗЮМЕ с 5–7 пунктами по возможности, 3–6 тематических
разделов, ## Выводы, ## Ограничения справки. Для выводов указывай степень уверенности
и номера источников. Целевой объём 900–1600 слов, соразмерно материалу.
Верни только Markdown. Библиографию и URL добавляет программа.
"""


def report_body(markdown: str) -> str:
    """Отделяет основной текст от библиографии модели."""
    value = strip_fences(markdown)
    header = SOURCES_RE.search(value)
    return (value[:header.start()] if header else value).rstrip()


def validate_citations(
    md: str, sources: dict[int, Source]
) -> tuple[str, list[int], list[int]]:
    """Убирает отсутствующие в реестре номера и возвращает использованные ID."""
    used: set[int] = set()
    orphans: set[int] = set()

    def replace(match: re.Match[str]) -> str:
        digits = match[1].lstrip("0") or "0"
        if len(digits) > 9:
            LOG.warning("Удалён слишком длинный номер источника")
            return ""
        number = int(digits)
        if number in sources:
            used.add(number)
            return f"[{number}]"
        orphans.add(number)
        return ""

    checked = CITATION_RE.sub(replace, report_body(md))
    if orphans:
        LOG.warning("Удалены номера вне реестра: %s", sorted(orphans))
    return checked, sorted(used), sorted(orphans)


def rebuild_sources_section(md: str, sources: dict[int, Source]) -> str:
    """Составляет библиографию только из записей, процитированных в тексте."""
    body, used, _ = validate_citations(md, sources)
    rows = []
    for index in used:
        source = sources[index]
        title = re.sub(r"[\[\]\r\n\\]", " ", source.title).strip()
        url = quote(source.url, safe=":/?&=+-._~%#@,;!$'*")
        rows.append(f"[{index}] [{title or source.domain}]({url})")
    return f"{body}\n\n## Источники\n\n" + "\n\n".join(rows) + "\n"


def _remove_model_urls(markdown: str) -> str:
    body = report_body(markdown)
    return URL_RE.sub("", MODEL_LINK_RE.sub(r"\1", body))


def finalize_report(md: str, sources: dict[int, Source]) -> str:
    """Удаляет модельные ссылки и проверяет цитаты перед записью."""
    body, used, _ = validate_citations(_remove_model_urls(md), sources)
    if len(used) < 3:
        LOG.warning("В справке процитировано меньше трёх разных источников")
    return rebuild_sources_section(body, sources)


def run_editor(llm: LLMClient, draft_md: str, state: ResearchState) -> str:
    """Редактирует черновик и восстанавливает список источников."""
    draft, used_in_draft, _ = validate_citations(_remove_model_urls(draft_md), state.sources)
    result = llm.generate(Role.EDITOR, EDITOR_SYSTEM_PROMPT, draft)
    eligible = {number: state.sources[number] for number in used_in_draft}
    return finalize_report(result, eligible)
