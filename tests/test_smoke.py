"""Офлайн-проверки пайплайна, библиографии и ограниченного поиска."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docx import Document
from docx.oxml.ns import qn
from google.genai import errors

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from agent_core import ResearchAgent, SearchError, TavilySearch  # noqa: E402
from config import Config  # noqa: E402
from editor import validate_citations  # noqa: E402
from llm_client import GeminiClient, LLMBlockedError, Role  # noqa: E402
from manager import TopicError, resolve_topic, run_manager  # noqa: E402
from mock_data import MockLLMClient, MockSearch  # noqa: E402
from utils import normalize_url, parse_json_safe  # noqa: E402


class PipelineTest(unittest.TestCase):
    """Проверяет отчёт, бюджет и контракты провайдеров без ключей."""

    def _invoke(self, directory: str, *args: str) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "GEMINI_API_KEY": "", "TAVILY_API_KEY": "",
               "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
               "LOG_FILE": str(Path(directory) / "analytics.log")}
        return subprocess.run(
            [sys.executable, str(PROJECT / "main.py"), *args],
            cwd=directory, env=env, encoding="utf-8", capture_output=True, timeout=30,
        )

    def test_cli_builds_word(self) -> None:
        """Проверяет настоящий DOCX, стили ссылок и происхождение библиографии."""
        with tempfile.TemporaryDirectory() as directory:
            result = self._invoke(directory, "--mock", "-q",
                                  "Скільки грошей влада України краде на війні")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            root = Path(directory)
            path, = (root / "output").glob("*/report.docx")
            self.assertEqual({item.name for item in path.parent.iterdir()},
                             {"report.docx", "TZ.txt", "draft.md", "final.md", "sources.json"})
            document = Document(path)
            body = "\n".join(paragraph.text for paragraph in document.paragraphs)
            for title in ("Аналитическая справка", "РЕЗЮМЕ", "Охват наблюдений", "Выводы",
                          "Ограничения справки", "Источники"):
                self.assertIn(title, body)
            for index in ("[1]", "[2]", "[3]"):
                citations = [run for paragraph in document.paragraphs
                             for run in paragraph.runs if run.text == index]
                self.assertTrue(citations)
                for run in citations:
                    self.assertTrue(run.bold)
                    self.assertEqual(run.font.size.pt, 9)
                    self.assertEqual(str(run.font.color.rgb), "0563C0")
            bold = [run.text for paragraph in document.paragraphs for run in paragraph.runs
                    if run.bold]
            self.assertIn("24 из 30", bold)
            self.assertNotIn("[999]", body)
            headings = [p for p in document.paragraphs if p.text == "Источники"]
            self.assertTrue(headings[0].paragraph_format.page_break_before)
            sources = json.loads((path.parent / "sources.json").read_text(encoding="utf-8"))
            self.assertEqual(len(sources), 8)
            links = document.element.body.xpath(".//w:hyperlink[@r:id]")
            self.assertEqual(len(links), 6)
            destinations = [document.part.rels[node.get(qn("r:id"))] for node in links]
            self.assertTrue(all(relation.is_external for relation in destinations))
            self.assertEqual({relation.target_ref for relation in destinations},
                             {sources[str(index)]["url"] for index in range(1, 4)})
            log = (root / "analytics.log").read_text(encoding="utf-8")
            self.assertEqual(log.count("Этап «"), 4)
            self.assertNotIn("JSON роли manager не прошёл", log)

    def test_markdown_only_and_catalog(self) -> None:
        """Проверяет режим Markdown и отказ от ввода вне каталога."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self._invoke(directory, "--mock", "--no-word", "--topic", "education")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(len(list(root.glob("output/*/final.md"))), 1)
            self.assertFalse(list(root.glob("output/*/report.docx")))
        with self.assertRaises(TopicError):
            resolve_topic("Произвольная тема вне каталога")

    def test_budget_and_invalid_citations(self) -> None:
        """Проверяет учёт запросов и защиту от номеров вне реестра."""
        config = replace(Config(mock_mode=True), max_tavily_calls_per_run=2)
        topic = resolve_topic("air-quality")
        llm = MockLLMClient(topic)
        manager = run_manager(llm, "air-quality")
        search = MockSearch()
        agent = ResearchAgent(config, llm, search, topic=topic, manager=manager)
        agent.run()
        self.assertEqual(search.calls, 2)
        self.assertEqual(agent.state.tavily_calls, 2)
        self.assertEqual(agent.state.tavily_credits, 4)
        cleaned, used, orphans = validate_citations("[001] и [999]", agent.state.sources)
        self.assertEqual((cleaned, used, orphans), ("[1] и ", [1], [999]))
        self.assertLessEqual(len(agent.evidence_digest()), config.max_evidence_chars)

    def test_empty_search(self) -> None:
        """При пустой выдаче генерация Word и синтез не запускаются."""
        topic = resolve_topic("education")
        llm = MockLLMClient(topic)
        manager = run_manager(llm, "education")
        search = MockSearch()
        search.calls = 10
        agent = ResearchAgent(Config(mock_mode=True), llm, search, topic=topic, manager=manager)
        with self.assertRaises(SearchError):
            agent.run()
        self.assertFalse(agent.state.sources)

    def test_parser_and_tavily_adapter(self) -> None:
        """Проверяет исправление JSON и отправку фиксированных параметров Tavily."""
        self.assertEqual(parse_json_safe("{'name': 'true', 'ok': true,}"),
                         {"name": "true", "ok": True})
        self.assertEqual(normalize_url("HTTPS://EXAMPLE.ORG/path/?utm_source=x&ref=a#anchor"),
                         "https://example.org/path?ref=a")
        self.assertEqual(normalize_url("https://a@example.org/"), "")
        with patch("agent_core.TavilyClient") as factory:
            adapter = TavilySearch(Config(tavily_key="test-key"))
            adapter.search("учебный запрос", search_depth="advanced", max_results=3)
            factory.return_value.search.assert_called_once_with(
                query="учебный запрос", search_depth="advanced", max_results=3,
                include_raw_content=False, topic="general", auto_parameters=False, timeout=60.0,
            )

    def test_gemini_fallback_and_blocking(self) -> None:
        """Меняет модель при 404 и завершает обработку при защитной блокировке."""
        with patch("llm_client.genai.Client") as factory, patch("llm_client.sleep"):
            generate = factory.return_value.models.generate_content
            not_found = errors.ClientError(404, {"error": {"message": "model not found"}})
            response = generate.return_value
            response.text = "готово"
            response.prompt_feedback = None
            response.candidates = []
            generate.side_effect = [not_found, response]
            client = GeminiClient(Config(gemini_key="test-key", llm_min_interval_sec=0.0))
            self.assertEqual(client.generate(Role.MANAGER, "роль", "вход"), "готово")
            self.assertEqual(client.models_used, list(client.config.fallback_models))
            generate.side_effect = None
            generate.reset_mock()
            response.prompt_feedback = SimpleNamespace(block_reason="SAFETY")
            with self.assertRaises(LLMBlockedError):
                client.generate(Role.MANAGER, "роль", "вход")
            self.assertEqual(generate.call_count, 1)


if __name__ == "__main__":
    unittest.main()
