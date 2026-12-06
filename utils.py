"""Обработка текста, URL, журналов и времени выполнения."""

from __future__ import annotations

import ast
import json
import logging
import re
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import monotonic
from typing import Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from bs4 import BeautifulSoup, Comment, FeatureNotFound
from rich.logging import RichHandler

LOG = logging.getLogger(__name__)
XML_CONTROL = re.compile(r"[^\x09\x0A\x0D\x20-\uD7FF\uE000-\uFFFD\U00010000-\U0010FFFF]")


def xml_text(text: str) -> str:
    """Заменяет неразрывные пробелы и удаляет символы вне XML 1.0."""
    return XML_CONTROL.sub("", text.replace("\u00a0", " "))


def clean_html(html: str) -> str:
    """Извлекает читаемый текст, удаляя скрипты, навигацию и комментарии."""
    try:
        soup = BeautifulSoup(html, "lxml")
    except FeatureNotFound:
        soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script,style,nav,footer,header,aside,form,noscript,iframe,svg"):
        tag.decompose()
    for comment in soup.find_all(string=lambda value: isinstance(value, Comment)):
        comment.extract()
    return " ".join(xml_text(soup.get_text(" ", strip=True)).split())


def sanitize_filename(name: str, max_len: int = 80) -> str:
    """Возвращает переносимое имя файла с сохранением кириллицы."""
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "", name)
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" ._")[:max_len].rstrip(" .")
    reserved = re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]",
                            cleaned.split(".")[0], re.I)
    return f"_{cleaned}" if reserved else cleaned or "report"


def normalize_url(url: str) -> str:
    """Канонизирует HTTP(S) URL для сравнения и убирает метки отслеживания."""
    try:
        url = url.strip()
        if re.search(r"[\s\\\x00-\x1f]", url):
            return ""
        parts = urlsplit(url)
        host = parts.hostname
        scheme = parts.scheme.lower()
        port = parts.port
        if not host or scheme not in {"http", "https"} or parts.username is not None:
            return ""
        netloc = f"[{host}]" if ":" in host else host
        if port is not None and (scheme, port) not in {("http", 80), ("https", 443)}:
            netloc = f"{netloc}:{port}"
        query = urlencode([
            (key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not key.lower().startswith("utm_") and key.lower() not in {"gclid", "fbclid"}
        ])
        return urlunsplit((scheme, netloc, parts.path.rstrip("/"), query, ""))
    except ValueError:
        return ""


def strip_fences(text: str) -> str:
    """Удаляет одну внешнюю пару ограждений Markdown."""
    stripped = text.strip().lstrip("\ufeff")
    match = re.fullmatch(r"\x60{3}(?:json|markdown|md)?[ \t]*\r?\n(.*?)\r?\n\x60{3}",
                         stripped, re.I | re.S)
    return match.group(1).strip() if match else stripped


def parse_json_safe(text: str) -> dict | None:
    """Разбирает объект JSON и восстанавливает несколько типичных дефектов синтаксиса."""
    candidate = strip_fences(text)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end < start:
        return None
    candidate = candidate[start:end + 1]
    if len(candidate) > 250000:
        return None
    try:
        parsed = json.loads(candidate)
    except (ValueError, RecursionError):
        tokens = re.compile(r''' "(?:\\.|[^"\\])*" | '(?:\\.|[^'\\])*'
                                | \b(?:true|false|null)\b ''', re.X)
        literals = {"true": "True", "false": "False", "null": "None"}
        try:
            restored = tokens.sub(lambda match: literals.get(match[0], match[0]), candidate)
            parsed = ast.literal_eval(restored)
        except (ValueError, SyntaxError, RecursionError, TypeError):
            return None
    return parsed if isinstance(parsed, dict) else None


class _Redact(logging.Filter):
    def __init__(self, secrets: tuple[str, ...]) -> None:
        super().__init__()
        self.secrets = tuple(secret for secret in secrets if secret)

    def filter(self, record: logging.LogRecord) -> bool:
        message = logging.Formatter().format(record)
        for secret in self.secrets:
            message = message.replace(secret, "[скрыто]")
        record.msg, record.args = message, ()
        record.exc_info, record.exc_text, record.stack_info = None, None, None
        return True


def setup_logging(
    log_file: Path, verbose: bool, *, secrets: tuple[str, ...] = ()
) -> logging.Logger:
    """Включает ротацию файла журнала и скрывает значения ключей."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    ))
    console = RichHandler(markup=False, show_path=False)
    console.setLevel(logging.INFO if verbose else logging.WARNING)
    for handler in (file_handler, console):
        handler.addFilter(_Redact(secrets))
    logging.basicConfig(level=logging.INFO, handlers=[file_handler, console], force=True)
    return logging.getLogger()


@contextmanager
def stage_timer(name: str, timings: dict[str, float]) -> Iterator[None]:
    """Записывает длительность этапа, включая запуск с ошибкой."""
    started = monotonic()
    try:
        yield
    finally:
        timings[name] = monotonic() - started
        LOG.info("Этап «%s»: %.2f с", name, timings[name])


def truncate(text: str, limit: int) -> str:
    """Обрезает строку до заданной длины с указанием усечения."""
    if len(text) <= limit:
        return text
    marker = "…[сокращено]"
    return text[:max(0, limit - len(marker))] + marker[:limit]
