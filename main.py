"""Точка входа CLI для поиска и формирования аналитической справки."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Sequence
from uuid import uuid4

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from agent_core import ResearchAgent, ResearchState, SearchError, TavilySearch
from config import ConfigError, load_config
from editor import finalize_report, run_editor, validate_citations
from llm_client import GeminiClient, LLMBlockedError, LLMError
from manager import TOPICS, TopicError, resolve_topic, run_manager
from mock_data import MockLLMClient, MockSearch
from utils import sanitize_filename, setup_logging, stage_timer
from word_generator import generate_word_report

LOG = logging.getLogger(__name__)
VERSION = "1.0.0"


def _iterations(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError("укажите число от 1 до 15") from error
    if not 1 <= value <= 15:
        raise argparse.ArgumentTypeError("число должно быть от 1 до 15")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Справки Word по публичным гражданским данным.")
    parser.add_argument("query", nargs="?", help="ключ или название темы из каталога")
    parser.add_argument("-q", "--query", "--topic", dest="named_query")
    parser.add_argument("--list-topics", action="store_true", help="показать каталог тем")
    parser.add_argument("-i", "--iterations", type=_iterations, help="лимит итераций от 1 до 15")
    parser.add_argument("-o", "--output", type=Path, help="родительский каталог отчётов")
    parser.add_argument("--mock", action="store_true", help="офлайн-прогон на вымышленных данных")
    parser.add_argument("-v", "--verbose", action="store_true", help="показать подробный журнал")
    parser.add_argument("--no-word", action="store_true", help="сохранить итоговый Markdown")
    parser.add_argument("--version", action="version", version=VERSION)
    return parser


def _show_topics(console: Console) -> None:
    table = Table(title="Темы исследований")
    table.add_column("Ключ")
    table.add_column("Тема")
    for key, topic in TOPICS.items():
        table.add_row(key, topic.title)
    console.print(table)


def _write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_registry(path: Path, state: ResearchState) -> None:
    sources = {number: asdict(source) for number, source in state.sources.items()}
    _write(path / "sources.json", json.dumps(sources, ensure_ascii=False, indent=2) + "\n")


def _finish(
    console: Console, path: Path, timings: dict[str, float], total: float,
    state: ResearchState, used: list[int], mock_mode: bool,
) -> None:
    if used:
        table = Table(title="Процитированные источники")
        table.add_column("ID", justify="right")
        table.add_column("Название")
        table.add_column("Домен")
        for index in used:
            item = state.sources[index]
            table.add_row(str(index), Text(item.title), item.domain)
        console.print(table)
    table = Table(title="Время выполнения")
    table.add_column("Этап")
    table.add_column("Секунды", justify="right")
    for stage, duration in timings.items():
        table.add_row(stage, f"{duration:.2f}")
    console.print(table)
    credits = "0, офлайн" if mock_mode else f"до {state.tavily_credits} за запросы"
    cost = "0 ₽, офлайн" if mock_mode else "0 ₽ при использовании бесплатных аккаунтов и квот"
    console.print(Panel(Text(
        f"{path}\nИсточники: {len(used)} из {len(state.sources)}\n"
        f"Итерации: {state.iteration}\nКредиты Tavily: {credits}\n"
        f"Общее время: {total:.2f} с\nОценка стоимости: {cost}"
    ), title="Справка готова", border_style="green"))


def main(argv: Sequence[str] | None = None) -> int:
    """Запускает четыре этапа и возвращает код завершения.

    Args:
        argv: Аргументы CLI либо None для чтения sys.argv.

    Returns:
        0 при успехе, 1 при ошибке, 2 без источников и 130 при прерывании.
    """
    args = _parser().parse_args(argv)
    console = Console()
    run_dir: Path | None = None
    state: ResearchState | None = None
    online: GeminiClient | None = None
    configured_logging = False
    started = monotonic()
    timings: dict[str, float] = {}
    if args.list_topics:
        _show_topics(console)
        return 0
    try:
        raw = args.named_query if args.named_query is not None else args.query
        if raw is None:
            _show_topics(console)
            raw = Prompt.ask("Ключ темы", console=console)
        topic = resolve_topic(raw)
        config = load_config(mock=args.mock)
        if args.iterations is not None:
            config = replace(config, max_iterations=args.iterations)
        if args.output is not None:
            config = replace(config, output_dir=args.output)
        setup_logging(config.log_file, args.verbose, secrets=(config.gemini_key, config.tavily_key))
        configured_logging = True
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = (config.output_dir /
                   f"{sanitize_filename(topic.title, 48)}_{timestamp}_{uuid4().hex[:8]}").resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
        if config.mock_mode:
            llm = MockLLMClient(topic)
            search = MockSearch()
        else:
            online = GeminiClient(config)
            llm = online
            search = TavilySearch(config)

        with stage_timer("Техническое задание", timings), console.status(
            "Подготовка технического задания", spinner_style="cyan"
        ):
            manager = run_manager(llm, raw)
            _write(run_dir / "TZ.txt", manager.tz + "\n")
        console.print(Panel(Text(manager.tz), title="Техническое задание", border_style="cyan"))

        agent = ResearchAgent(config, llm, search, topic=topic, manager=manager)
        state = agent.state
        with stage_timer("Исследование", timings), console.status(
            "Поиск и оценка доказательств", spinner_style="green"
        ):
            draft = agent.run()
            _write(run_dir / "draft.md", finalize_report(draft, state.sources))
            _save_registry(run_dir, state)
        for iteration, reflection in enumerate(state.reflections, 1):
            console.print(Panel(
                Text(f"Покрытие: {reflection['coverage_score']}%\n{reflection['missing_info']}"),
                title=f"Оценка доказательств · {iteration}", border_style="green",
            ))

        with stage_timer("Редактура", timings), console.status(
            "Редактура и проверка ссылок", spinner_style="magenta"
        ):
            try:
                final = run_editor(llm, draft, state)
            except LLMBlockedError:
                raise
            except LLMError:
                LOG.warning("Редактура недоступна, сохранён проверенный черновик", exc_info=True)
                final = finalize_report(draft, state.sources)
            _write(run_dir / "final.md", final)

        target = run_dir / "final.md"
        if not args.no_word:
            with stage_timer("Создание Word", timings), console.status(
                "Создание Word", spinner_style="yellow"
            ):
                target = generate_word_report(
                    final, state.sources, manager.neutral_topic, run_dir / "report.docx",
                    {"models": llm.models_used, "iterations": state.iteration,
                     "mock": config.mock_mode},
                )
        _, used, _ = validate_citations(final, state.sources)
        _finish(console, target, timings, monotonic() - started, state, used, config.mock_mode)
        return 0
    except (TopicError, ConfigError, EOFError) as error:
        console.print(Text(str(error) or "Ввод завершён.", style="red"))
        return 1
    except KeyboardInterrupt:
        if configured_logging:
            LOG.warning("Запуск прерван пользователем")
        console.print(Text("Запуск прерван. Собранные источники сохраняются.", style="yellow"))
        return 130
    except SearchError as error:
        LOG.exception("Исследование завершилось без источников")
        console.print(Text(str(error), style="red"))
        return 2
    except LLMError as error:
        LOG.exception("Ошибка генерации")
        console.print(Text(str(error), style="red"))
        return 1
    except Exception:
        if configured_logging:
            LOG.exception("Ошибка запуска")
        console.print(Text("Запуск завершился с ошибкой. Проверьте пути и журнал.", style="red"))
        return 1
    finally:
        if run_dir is not None and state is not None and state.sources:
            try:
                _save_registry(run_dir, state)
            except OSError:
                LOG.exception("Не удалось сохранить реестр источников")
        if online is not None:
            try:
                online.close()
            except Exception:
                LOG.warning("Не удалось закрыть транспорт Gemini", exc_info=True)


if __name__ == "__main__":
    raise SystemExit(main())
