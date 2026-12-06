"""Учебные ответы, позволяющие запустить конвейер без сети."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

from llm_client import Role
from manager import Topic, _fallback

FIXTURES = (
    ("statistics.example.org", "Методика основного показателя",
     "В учебной выборке показатель опубликован для 24 из 30 наблюдений."),
    ("audit.example.com", "Проверка полноты регистрации",
     "Учебная проверка отнесла шесть пропусков к отсутствию записей в исходном наборе."),
    ("research.example.net", "Независимая сверка двух методик",
     "Учебная сверка показывает, что сравнение возможно только при одинаковом знаменателе."),
    ("docs.example.org", "Пояснения к пересмотру наблюдений",
     "Учебная публикация уточняет порядок ретроспективных исправлений."),
    ("data.example.com", "Паспорт набора данных",
     "Учебный паспорт определяет единицу наблюдения и границы обобщения."),
    ("overview.example.net", "Обзор изменений покрытия",
     "Учебный обзор отмечает изменение охвата между периодами."),
    ("methods.example.org", "Сопоставимость данных",
     "Учебная методика рекомендует указывать знаменатель каждой оценки."),
    ("reports.example.com", "Позиция составителя",
     "Учебная позиция объясняет, почему предварительные записи пересматриваются."),
)


class MockSearch:
    """Возвращает вымышленные источники с адресами в зарезервированных доменах."""

    def __init__(self) -> None:
        self.calls = 0

    def search(self, query: str, *, search_depth: str, max_results: int) -> object:
        """Возвращает следующую пару источников через один из двух форматов API."""
        offset = self.calls * 2
        self.calls += 1
        rows = [
            {"url": f"https://{host}/demo", "title": f"Пример. {title}",
             "content": content, "score": 0.9 - index * 0.04, "published_date": "2025"}
            for index, (host, title, content) in enumerate(FIXTURES[offset:offset + 2], offset)
        ][:max_results]
        return {"results": rows} if self.calls % 2 else SimpleNamespace(results=rows)


class MockLLMClient:
    """Формирует детерминированные ответы для всех ролей."""

    def __init__(self, topic: Topic) -> None:
        self.topic = topic
        self.models_used = ["офлайн-имитация"]
        self.fixture = _fallback(topic)
        self.titles_by_id: dict[int, str] = {}

    def _report(self, *, edited: bool) -> str:
        claims = [
            "В учебной выборке показатель опубликован для **24 из 30** наблюдений.",
            "Учебная проверка связала шесть пропусков с отсутствием исходных записей.",
            "Сопоставление учебных оценок требует одинакового знаменателя.",
        ]
        lines = [f"# {self.topic.title}"]
        if edited:
            lines += ["", "## РЕЗЮМЕ", "",
                      "Данные и организации в этой справке вымышлены.", ""]
            for index, claim in enumerate(claims, 1):
                if index in self.titles_by_id:
                    lines.append(f"- {claim} [{index}]")
        lines += ["", "## Контекст и постановка вопроса", "",
                  "Учебный пример показывает, как связать выводы с реестром источников."]
        headings = ("Охват наблюдений", "Полнота записей", "Сопоставимость оценок")
        for index, (heading, claim) in enumerate(zip(headings, claims), 1):
            if index in self.titles_by_id:
                lines += ["", f"## {heading}", "", f"{claim} [{index}]"]
        lines += ["", "## Противоречия и пробелы в данных", "",
                  "Выборка предназначена для проверки отчёта, а не для оценки показателей."]
        if edited:
            lines += ["", "## Выводы", ""]
            if 1 in self.titles_by_id:
                lines.append("Для оценки полноты нужно сохранять общий размер выборки [1].")
            lines += ["", "## Ограничения справки", "",
                      "Значения условны, а URL ведут на зарезервированные домены примеров."]
        # Подменённая библиография проверяет, что редактор использует реестр.
        lines += ["", "## Источники", "", "[999] [Непроверенный пример](https://example.test/)"]
        return "\n".join(lines)

    def generate(
        self, role: Role, system: str, prompt: str, *,
        json_mode: bool = False,
    ) -> str:
        """Возвращает учебный JSON или текст справки в зависимости от роли."""
        if role is Role.MANAGER:
            data = {"tz": self.fixture.tz, "subquestions": self.fixture.subquestions}
        elif role is Role.PLANNER:
            payload = json.loads(prompt)
            data = {"focus": "Учебные данные", "query_ids": list(map(int, payload["catalog"]))[:5]}
        elif role is Role.REFLECTOR:
            data = {
                "is_sufficient": True, "coverage_score": 90,
                "covered_subquestions": self.fixture.subquestions,
                "uncovered_subquestions": [], "conflicts": [],
                "missing_info": "Пример не применим к реальным данным.",
                "evidence_quality_notes": "Учебные выдержки.",
                "next_query_ids": [],
            }
        elif role is Role.SYNTHESIZER:
            evidence = json.loads(prompt)["evidence"]
            self.titles_by_id = {int(index): title for index, title in
                                 re.findall(r"^\[([0-9]+)\] (.+)$", evidence, re.M)}
            return self._report(edited=False)
        elif role is Role.EDITOR:
            return self._report(edited=True)
        else:
            raise ValueError(f"Неизвестная роль: {role}")
        return json.dumps(data, ensure_ascii=False)
