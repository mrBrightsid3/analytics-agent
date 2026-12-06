"""Преобразование Markdown в Word и проверка OOXML-ссылок."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from docx import Document
from docx.document import Document as WordDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

from agent_core import Source
from editor import validate_citations
from utils import clean_html, normalize_url, xml_text

LOG = logging.getLogger(__name__)
FONT = "Calibri"
INLINE_RE = re.compile(
    r"\[(?P<link_text>(?:\[[0-9]+\]|[^\[\]\n])+)\]"
    r"\((?P<link_url>(?:https?|ftp)://[^\s()]+)\)"
    r"|\*\*(?P<bold>.+?)\*\*"
    r"|(?<!\*)\*(?P<italic>[^*\n]+)\*(?!\*)"
    r"|\[(?P<cite>[0-9]{1,3})\]"
)
HEADING = re.compile(r"^(#{1,4})[ \t]+(.+?)\s*#*\s*$")
BULLET = re.compile(r"^([ \t]*)[-*+][ \t]+(.+)$")
NUMBER = re.compile(r"^[ \t]*[0-9]+[.)][ \t]+(.+)$")
FENCE = re.compile(r"^\s*(?:\x60{3,}|~{3,})")
RULE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
HTML = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s[^<>]*)?/?>")


def _property(parent, key: str, value: str) -> None:
    element = OxmlElement(f"w:{key}")
    element.set(qn("w:val"), value)
    parent.append(element)


def add_hyperlink(
    paragraph: Paragraph, text: str, url: str, *, color: str = "0563C0",
    underline: bool = True, bold: bool = False, size_pt: float | None = None,
    italic: bool = False,
) -> None:
    """Добавляет внешнее гиперссылочное отношение и оформленный текст."""
    identifier = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), identifier)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for attribute in ("ascii", "hAnsi", "cs"):
        fonts.set(qn(f"w:{attribute}"), FONT)
    props.append(fonts)
    if bold:
        _property(props, "b", "1")
    if italic:
        _property(props, "i", "1")
    _property(props, "color", color)
    if size_pt is not None:
        _property(props, "sz", str(int(size_pt * 2)))
        _property(props, "szCs", str(int(size_pt * 2)))
    if underline:
        _property(props, "u", "single")
    content = OxmlElement("w:t")
    content.text = xml_text(text)
    if content.text != content.text.strip():
        content.set(qn("xml:space"), "preserve")
    run.append(props)
    run.append(content)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def _plain(
    paragraph: Paragraph, text: str, *, bold: bool, italic: bool,
    size: float | None, citation: bool = False,
) -> None:
    if not text:
        return
    run = paragraph.add_run(text)
    if bold or citation:
        run.bold = True
    if italic:
        run.italic = True
    if citation:
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(5, 99, 192)
    elif size is not None:
        run.font.size = Pt(size)


def _add_formatted_text(
    paragraph: Paragraph, text: str, *, bold: bool = False, italic: bool = False,
    size: float | None = None, depth: int = 0,
) -> None:
    text = xml_text(text)
    style = {"bold": bold, "italic": italic, "size": size}
    if depth >= 5:
        _plain(paragraph, text, **style)
        return
    cursor = 0
    for match in INLINE_RE.finditer(text):
        _plain(paragraph, text[cursor:match.start()], **style)
        if match["link_url"] and normalize_url(match["link_url"]):
            add_hyperlink(paragraph, match["link_text"], match["link_url"],
                          bold=bold, italic=italic, size_pt=size)
        elif match["bold"] is not None:
            _add_formatted_text(paragraph, match["bold"], bold=True, italic=italic,
                                size=size, depth=depth + 1)
        elif match["italic"] is not None:
            _add_formatted_text(paragraph, match["italic"], bold=bold, italic=True,
                                size=size, depth=depth + 1)
        else:
            _plain(paragraph, match[0], **style, citation=match["cite"] is not None)
        cursor = match.end()
    _plain(paragraph, text[cursor:], **style)


def _base_styles(document: WordDocument) -> None:
    for section in document.sections:
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
        section.top_margin = section.bottom_margin = Cm(2)
        section.left_margin = section.right_margin = Cm(2)
    for name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Heading 3",
                 "Heading 4", "List Bullet", "List Bullet 2", "List Number", "Quote"):
        style = document.styles[name]
        style.font.name = FONT
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for attribute in ("asciiTheme", "hAnsiTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{attribute}"), None)
        for attribute in ("ascii", "hAnsi", "cs"):
            fonts.set(qn(f"w:{attribute}"), FONT)
    normal = document.styles["Normal"]
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(7)


def _title_page(document: WordDocument, topic: str, meta: dict) -> None:
    heading = document.add_paragraph(style="Title")
    heading.paragraph_format.space_before = Pt(104)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    heading.add_run(xml_text(topic)).font.size = Pt(24)
    subtitle = document.add_paragraph("Аналитическая справка", style="Subtitle")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(27)
    now = datetime.now().astimezone()
    model_names = ", ".join(meta.get("models", [])) or "не указаны"
    rows = [
        now.strftime("%d.%m.%Y"),
        f"Источников в справке: {meta['source_count']}",
        f"Итераций исследования: {meta.get('iterations', 'не указано')}",
        f"Модели: {model_names}",
        f"Время генерации: {now.strftime('%H:%M %z')}",
    ]
    if meta.get("mock"):
        rows.append("Демонстрационные данные")
    for line in rows:
        paragraph = document.add_paragraph(xml_text(line))
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note = document.add_paragraph()
    note.paragraph_format.space_before = Pt(29)
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.add_run(
        "Подготовлено автоматизированной системой на основе источников. "
        "Перед использованием в решениях проверьте выводы по первоисточникам."
    ).font.size = Pt(9)


def _add_markdown(document: WordDocument, body: str) -> None:
    in_code = False
    pending: list[str] = []

    def flush() -> None:
        if pending:
            _add_formatted_text(document.add_paragraph(), " ".join(pending))
            pending.clear()

    for raw in body.splitlines():
        stripped = raw.strip()
        if FENCE.match(raw):
            flush()
            in_code = not in_code
            continue
        if in_code:
            run = document.add_paragraph().add_run(xml_text(raw))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            continue
        if not stripped or RULE.fullmatch(stripped):
            flush()
            continue
        heading = HEADING.fullmatch(stripped)
        bullet = BULLET.fullmatch(raw)
        number = NUMBER.fullmatch(raw)
        text = stripped
        if heading:
            flush()
            paragraph = document.add_heading(level=len(heading[1]))
            text = heading[2]
        elif bullet:
            flush()
            nested = len(bullet[1].expandtabs(4)) >= 2
            paragraph = document.add_paragraph(style="List Bullet 2" if nested else "List Bullet")
            text = bullet[2]
        elif number:
            flush()
            paragraph = document.add_paragraph(style="List Number")
            text = number[1]
        elif stripped.startswith("> "):
            flush()
            paragraph = document.add_paragraph(style="Quote")
            text = stripped[2:]
        else:
            pending.append(clean_html(text) if HTML.search(text) else text)
            continue
        _add_formatted_text(paragraph, clean_html(text) if HTML.search(text) else text)
    flush()


def _add_sources(document: WordDocument, used: list[int], sources: dict[int, Source]) -> None:
    heading = document.add_heading("Источники", level=1)
    heading.paragraph_format.page_break_before = True
    for index in used:
        source = sources[index]
        entry = document.add_paragraph()
        entry.paragraph_format.keep_together = True
        entry.add_run(f"[{index}] ").bold = True
        add_hyperlink(entry, source.title, source.url)
        entry.add_run().add_break()
        add_hyperlink(entry, source.url, source.url, color="595959", size_pt=9)
        entry.add_run().add_break()
        details = source.domain
        if source.published:
            details += f" · {source.published}"
        run = entry.add_run(xml_text(details))
        run.italic = True
        run.font.size = Pt(8)


def generate_word_report(
    markdown_text: str, sources: dict[int, Source], topic: str,
    output_path: str | Path, meta: dict | None = None,
) -> Path:
    """Записывает Word, проверяет повторное открытие и разрешение гиперссылок.

    Args:
        markdown_text: Разметка отчёта.
        sources: Реестр допустимых источников по ID.
        topic: Название на обложке.
        output_path: Путь итогового файла.
        meta: Итерации, список моделей и признак демонстрационных данных.

    Returns:
        Абсолютный путь сохранённого документа.

    Raises:
        ValueError: В сохранённом документе есть неразрешимая внешняя ссылка.
    """
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    body, used, _ = validate_citations(markdown_text, sources)
    document = Document()
    _base_styles(document)
    props = document.core_properties
    props.title = xml_text(topic)
    props.author = "Analytics Agent"
    props.created = datetime.now(timezone.utc)
    props.comments = "Аналитическая справка по открытым источникам"
    _title_page(document, topic, {**(meta or {}), "source_count": len(used)})
    body = re.sub(r"\A#[ \t]+[^\n]+\n+", "", body)
    first_paragraph = len(document.paragraphs)
    _add_markdown(document, body)
    if len(document.paragraphs) > first_paragraph:
        document.paragraphs[first_paragraph].paragraph_format.page_break_before = True
    _add_sources(document, used, sources)
    temporary = path.with_name(f".{path.stem}-{uuid4().hex}.docx")
    try:
        document.save(temporary)
        verified = Document(temporary)
        links = verified.element.body.xpath(".//w:hyperlink[@r:id]")
        for link in links:
            relation = verified.part.rels.get(link.get(qn("r:id")))
            if relation is None or not relation.is_external:
                raise ValueError("В документе обнаружена неразрешимая внешняя ссылка.")
        if not links:
            LOG.warning("В документе нет внешних гиперссылок")
        LOG.info("Word проверен: %d абзацев, %d внешних ссылок",
                 len(verified.paragraphs), len(links))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
