"""Поддерживаемые темы и подготовка нейтрального технического задания."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from llm_client import LLMClient, Role, structured

LOG = logging.getLogger(__name__)


class TopicError(ValueError):
    """Тема отсутствует в публичном исследовательском каталоге."""


@dataclass(frozen=True)
class SearchQuery:
    """Заранее заданная гражданская поисковая формулировка."""

    query: str
    lang: str


@dataclass(frozen=True)
class Topic:
    """Название, допустимые псевдонимы и поисковые формулировки темы."""

    title: str
    aliases: tuple[str, ...]
    queries: tuple[SearchQuery, ...]


def _queries(*rows: tuple[str, str]) -> tuple[SearchQuery, ...]:
    return tuple(SearchQuery(query, lang) for lang, query in rows)


TOPICS = {
    "public-spending": Topic(
        "Контроль публичных расходов и закупок в Украине",
        ("Скільки грошей влада України краде на війні",
         "Сколько денег власть Украины крадет на войне",
         "публичные расходы и закупки украины"),
        _queries(
            ("ru", "Украина государственные закупки аудит публичные расходы отчёт"),
            ("en", "Ukraine public expenditure audit procurement OECD World Bank"),
            ("uk", "Рахункова палата публічні закупівлі річний звіт контроль видатків"),
            ("uk", "Держаудитслужба моніторинг публічних закупівель узагальнені результати"),
            ("en", "Ukraine civilian public procurement transparency Prozorro methodology"),
            ("ru", "Украина бюджет прозрачность публичные расходы методология оценки"),
            ("en", "Ukraine PEFA public financial management budget oversight civilian"),
            ("uk", "Prozorro публічні закупівлі річний звіт статистика методологія"),
            ("en", "Ukraine public procurement civilian integrity audit limitations OECD"),
        ),
    ),
    "air-quality": Topic(
        "Качество воздуха в городах и мониторинг PM2.5",
        ("качество воздуха", "загрязнение воздуха в городах", "urban air quality"),
        _queries(
            ("ru", "качество городского воздуха PM2.5 мониторинг ВОЗ"),
            ("en", "WHO urban air quality PM2.5 global database methodology"),
            ("en", "European Environment Agency urban PM2.5 air quality annual report"),
            ("ru", "загрязнение воздуха в городах ВОЗ мелкие частицы данные"),
            ("en", "urban air pollution PM2.5 monitoring coverage uncertainty"),
            ("en", "OECD exposure to PM2.5 urban population indicators methods"),
            ("ru", "измерение концентрации PM2.5 городские станции мониторинга методика"),
            ("en", "WHO PM2.5 annual guideline measurement health evidence"),
            ("en", "OpenAQ urban air quality network coverage measurement comparability"),
        ),
    ),
    "education": Topic(
        "Доступность школьного образования и сопоставимость показателей",
        ("доступность образования", "школьное образование", "education access"),
        _queries(
            ("ru", "ЮНЕСКО доступность школьного образования дети вне школы статистика"),
            ("en", "UNESCO UIS out of school children attendance indicators methodology"),
            ("en", "UNICEF school access education disparities household survey"),
            ("ru", "Всемирный банк школьное образование посещаемость неравенство"),
            ("en", "World Bank education access enrollment completion data methodology"),
            ("en", "OECD education at a glance access enrolment definition"),
            ("ru", "доступность школьного образования статистика ограничения ЮНЕСКО"),
            ("en", "UNESCO education monitoring rural urban access disaggregated estimates"),
            ("en", "UNICEF education out of school estimates measurement gaps"),
        ),
    ),
}

QUESTIONS = (
    "Как определяются основные показатели и за какие периоды доступны данные?",
    "Что показывают первичные документы и какие выводы они позволяют сделать?",
    "Какие методы используют независимые исследователи и как расходятся результаты?",
    "Какие разногласия, пробелы и ограничения нужно учесть при сравнении?",
)
MANAGER_SYSTEM_PROMPT = """
Составь нейтральное русскоязычное ТЗ для заданной темы из каталога.
Сохрани гражданский предмет и предложи 4–6 проверяемых исследовательских вопросов.
ТЗ объёмом 200–300 слов должно содержать цель, нумерованные вопросы, требования к
доказательствам, критерии достаточности и ограничения. Отдай приоритет первичным
официальным источникам и поиску на русском, английском и языке региона.
Различай результаты проверок, открытые дела, публикации, оценки и неподтверждённые
утверждения. Приводи статус дела и атрибуцию при упоминании обвинений.
Ответ: {"tz":"строка","subquestions":["строка"]}.
"""


@dataclass(frozen=True)
class ManagerResult:
    """Гражданская тема, техническое задание и исследовательские вопросы."""

    neutral_topic: str
    tz: str
    subquestions: list[str]


def resolve_topic(raw_query: str) -> Topic:
    """Находит тему по ключу, названию или зарегистрированному псевдониму.

    Raises:
        TopicError: Ввод не соответствует теме из каталога.
    """
    normalized = " ".join(raw_query.casefold().split()).strip(" ?!.")
    for key, topic in TOPICS.items():
        labels = (key, topic.title, *topic.aliases)
        if normalized in {label.casefold() for label in labels}:
            return topic
    raise TopicError("Выберите тему из каталога. Список доступен через --list-topics.")


def _valid(data: dict) -> bool:
    tz = data.get("tz")
    questions = data.get("subquestions")
    return (
        isinstance(tz, str) and 200 <= len(tz.split()) <= 300
        and isinstance(questions, list) and 4 <= len(questions) <= 6
        and all(isinstance(item, str) and 0 < len(item.strip()) <= 400 for item in questions)
    )


def _fallback(topic: Topic) -> ManagerResult:
    numbered = "\n".join(f"{index}. {item}" for index, item in enumerate(QUESTIONS, 1))
    tz = f"""Цель. Подготовить справку по теме «{topic.title}». Установить, какие выводы
допускают открытые данные, за какие периоды они доступны и какие различия в определениях
влияют на сравнение. Для каждого показателя сохранять исходную единицу измерения,
охват наблюдений и метод подсчёта.

Исследовательские вопросы
{numbered}

Требования к доказательствам. Вести поиск на русском и английском языках, а также на
языке региона, если он предусмотрен для темы. Приоритет имеют исходные наборы данных,
отчёты официальных учреждений, научные статьи и документация к методикам. Для каждого
утверждения указать источник и различать опубликованное наблюдение, оценку, интерпретацию
и сообщение, которое пока нельзя независимо проверить. Если документы расходятся,
указать, относятся ли они к одинаковым периодам, территориям и объектам наблюдения.

Критерии достаточности. По возможности подтвердить ключевые выводы первичным документом
и независимым источником. Учитывать происхождение данных: цитирование одного отчёта
несколькими изданиями не даёт независимых подтверждений. При анализе расходов различать
выявленные процедурные нарушения, финансовые потери и суммы контрактов. При анализе
статистических показателей фиксировать знаменатель, способ агрегации и пропуски.

Ограничения. Учитывать территориальный охват, задержку публикаций, изменения методологии
и ограничения доступа к полным текстам. Формулировать выводы с той точностью, которую
позволяют источники. Если данных по вопросу недостаточно, описать границы поиска и
указать, какой документ или показатель позволил бы закрыть пробел. Отдельно отметить
выводы, которые нельзя переносить на другие периоды или группы наблюдений."""
    return ManagerResult(topic.title, tz, list(QUESTIONS))


def run_manager(llm: LLMClient, raw_query: str) -> ManagerResult:
    """Составляет ТЗ для выбранной темы с резервным локальным шаблоном."""
    topic = resolve_topic(raw_query)
    prompt = json.dumps({"neutral_topic": topic.title}, ensure_ascii=False)
    data = structured(llm, Role.MANAGER, MANAGER_SYSTEM_PROMPT, prompt, _valid)
    if data is None:
        LOG.warning("Менеджер использует локальный шаблон ТЗ")
        return _fallback(topic)
    return ManagerResult(topic.title, data["tz"].strip(), data["subquestions"])
