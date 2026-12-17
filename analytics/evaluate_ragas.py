"""RAGAS evaluation of the RAG chain on the gold set and export to Excel.

Steps:
    1. Read questions and reference answers from the gold set (``gold_set.xlsx``,
       columns ``Question`` and ``Answer``).
    2. Run every question through the RAG chain and save the answer and the
       retrieved chunks.
    3. Score every question with RAGAS metrics (the judge LLM is called via Groq,
       embeddings are the same bge-m3 as in the vector store).
    4. Export a report: question | reference answer | chunks | model answer | metrics.

Progress is saved to ``results/ragas_results.json`` after every question, so if
the Groq rate limit is hit, simply run the script again: answers and metrics
that are already computed are not requested again.

Example:
    uv run python -m analytics.evaluate_ragas              # full run
    uv run python -m analytics.evaluate_ragas --limit 5    # first 5 questions only
    uv run python -m analytics.evaluate_ragas --export-only
"""

import argparse
import json
import math
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from analytics.evaluate_retrieval import first_hit_rank
from src.config.settings import settings

ANALYTICS_DIR = Path(__file__).parent
DEFAULT_GOLD_PATH = ANALYTICS_DIR / "gold_set.xlsx"
# Article numbers that contain the answer to every gold set question (for MRR)
ARTICLES_PATH = ANALYTICS_DIR / "gold_set_articles.json"
RESULTS_DIR = ANALYTICS_DIR / "results"
RESULTS_PATH = RESULTS_DIR / "ragas_results.json"
REPORT_PATH = RESULTS_DIR / "ragas_report.xlsx"

# ragas 0.4 marks the metric classes used by evaluate() as deprecated; they still work
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Metric name in the report -> human-readable description for the summary sheet
METRICS: dict[str, str] = {
    "faithfulness": "Ответ опирается только на найденные чанки (нет галлюцинаций)",
    "answer_relevancy": "Ответ отвечает именно на заданный вопрос",
    "context_precision": "Релевантные чанки стоят выше нерелевантных",
    "context_recall": "Найденные чанки содержат всё, что есть в эталонном ответе",
    "answer_correctness": "Ответ совпадает с эталонным по фактам и смыслу",
}
# Retrieval metric computed without an LLM from the articles of the retrieved chunks
RETRIEVAL_METRICS: dict[str, str] = {
    "MRR": "1 / место первого чанка из нужной статьи (0, если не найден); среднее = MRR",
}
REPORT_METRICS = {**METRICS, **RETRIEVAL_METRICS}


def load_gold_set(path: Path) -> list[dict[str, Any]]:
    """Read questions and reference answers from the gold set Excel file.

    The first row is a header; the ``Question`` and ``Answer`` columns are
    found by name (case-insensitive), so column order does not matter.

    Args:
        path (Path): Path to the ``.xlsx`` file.

    Returns:
        list[dict[str, Any]]: Items with ``question`` and ``reference``.

    Raises:
        ValueError: If the header has no ``Question`` or ``Answer`` column.
    """
    sheet = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = sheet.iter_rows(values_only=True)
    header = [str(cell or "").strip().lower() for cell in next(rows)]
    if "question" not in header or "answer" not in header:
        raise ValueError(f"В {path.name} нужны столбцы Question и Answer, найдено: {header}")

    q_col, a_col = header.index("question"), header.index("answer")
    return [
        {"question": str(row[q_col]).strip(), "reference": str(row[a_col]).strip()}
        for row in rows
        if row[q_col] and row[a_col]
    ]


def load_results() -> dict[str, dict[str, Any]]:
    """Load saved progress.

    Returns:
        dict[str, dict[str, Any]]: Saved items keyed by question text.
    """
    if not RESULTS_PATH.exists():
        return {}
    return {item["question"]: item for item in json.loads(RESULTS_PATH.read_text("utf-8"))}


def save_results(items: list[dict[str, Any]]) -> None:
    """Save progress (answers, chunks and metrics) to JSON.

    Args:
        items (list[dict[str, Any]]): Items in gold set order.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), "utf-8")


def is_missing(value: Any) -> bool:
    """Check whether a metric value is absent or NaN (RAGAS returns NaN on failure).

    Args:
        value (Any): Metric value.

    Returns:
        bool: True if the metric has to be computed again.
    """
    return value is None or (isinstance(value, float) and math.isnan(value))


def generate_answers(items: list[dict[str, Any]]) -> bool:
    """Run the RAG chain for items that do not have an answer yet.

    Args:
        items (list[dict[str, Any]]): Gold set items, updated in place.

    Returns:
        bool: True if all items have answers, False if the run stopped on an error.
    """
    from src.rag.chain import build_rag_chain

    todo = [item for item in items if not item.get("answer")]
    if not todo:
        return True

    chain = build_rag_chain()
    for n, item in enumerate(todo, start=1):
        print(f"[ответ {n}/{len(todo)}] {item['question']}")
        try:
            result = chain.invoke({"question": item["question"]})
        except Exception as error:  # noqa: BLE001 - rate limit, network, etc.
            print(f"\nОшибка LLM: {error}\nПрогресс сохранён, запустите скрипт позже.")
            return False

        item["answer"] = result["answer"]
        item["contexts"] = [doc.page_content for doc in result["docs"]]
        item["articles"] = [doc.metadata.get("article") for doc in result["docs"]]
        save_results(items)
        time.sleep(settings.ragas_delay_sec)
    return True


def build_ragas_components() -> tuple[Any, Any, list[Any]]:
    """Create the RAGAS judge LLM, embeddings and metric objects.

    Returns:
        tuple[Any, Any, list[Any]]: ``(llm, embeddings, metrics)``.
    """
    from langchain_groq import ChatGroq
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    from src.embeddings.embedder import get_embeddings

    judge = ChatGroq(
        model=settings.ragas_llm_model,
        temperature=0,
        api_key=settings.groq_api_key,
        timeout=settings.llm_timeout_sec,
        max_retries=settings.llm_max_retries,
    )
    metrics = [
        Faithfulness(name="faithfulness"),
        ResponseRelevancy(name="answer_relevancy", strictness=1),
        LLMContextPrecisionWithReference(name="context_precision"),
        LLMContextRecall(name="context_recall"),
        AnswerCorrectness(name="answer_correctness"),
    ]
    return LangchainLLMWrapper(judge), LangchainEmbeddingsWrapper(get_embeddings()), metrics


def score_answers(items: list[dict[str, Any]]) -> None:
    """Compute RAGAS metrics for items that have an answer but miss some metrics.

    Questions are scored one by one, so progress is saved after each of them.

    Args:
        items (list[dict[str, Any]]): Items with answers, updated in place.
    """
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate

    todo = [
        item
        for item in items
        if item.get("answer") and any(is_missing(item.get(name)) for name in METRICS)
    ]
    if not todo:
        return

    llm, embeddings, all_metrics = build_ragas_components()
    run_config = RunConfig(max_workers=1, timeout=180, max_retries=5, max_wait=60)

    for n, item in enumerate(todo, start=1):
        print(f"[метрики {n}/{len(todo)}] {item['question']}")
        sample = SingleTurnSample(
            user_input=item["question"],
            response=item["answer"],
            retrieved_contexts=item["contexts"],
            reference=item["reference"],
        )
        metrics = [metric for metric in all_metrics if is_missing(item.get(metric.name))]
        result = evaluate(
            EvaluationDataset(samples=[sample]),
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=False,
        )
        scores = result.scores[0]
        for metric in metrics:
            value = scores.get(metric.name)
            item[metric.name] = None if is_missing(value) else round(float(value), 3)
        print("    " + "  ".join(f"{name}={item.get(name)}" for name in METRICS))
        save_results(items)

        failed = [metric.name for metric in metrics if is_missing(item.get(metric.name))]
        if failed:
            # Usually the Groq rate limit (tokens per day): going on would only produce NaN
            print(
                f"\nНе посчитались метрики {failed}: скорее всего, исчерпан лимит Groq.\n"
                "Прогресс сохранён, запустите скрипт позже, он продолжит с этого вопроса."
            )
            return
        time.sleep(settings.ragas_delay_sec)


def add_reciprocal_ranks(items: list[dict[str, Any]], path: Path = ARTICLES_PATH) -> None:
    """Compute the reciprocal rank of the first chunk from an expected article.

    The value per question is ``1 / rank`` (0 if no expected article was
    retrieved); the mean over questions is MRR. No LLM calls are needed: the
    article numbers of the retrieved chunks are saved together with the answers.

    Args:
        items (list[dict[str, Any]]): Items with ``articles`` of retrieved chunks,
            updated in place with the ``MRR`` field.
        path (Path): JSON file with ``question`` and ``expected_articles`` items.
    """
    if not path.exists():
        print(f"Нет файла {path.name}: MRR не посчитан")
        return
    expected = {
        entry["question"]: entry["expected_articles"]
        for entry in json.loads(path.read_text("utf-8"))
    }
    for item in items:
        articles = expected.get(item["question"])
        if not articles or "articles" not in item:
            item["MRR"] = None
            continue
        rank = first_hit_rank(item["articles"], articles)
        item["MRR"] = round(1 / rank, 3) if rank else 0.0


def mean(values: list[Any]) -> float | None:
    """Average of the non-missing values.

    Args:
        values (list[Any]): Metric values, may contain None.

    Returns:
        float | None: Mean rounded to 3 digits, or None if there are no values.
    """
    present = [v for v in values if not is_missing(v)]
    return round(sum(present) / len(present), 3) if present else None


def export_report(items: list[dict[str, Any]], path: Path = REPORT_PATH) -> None:
    """Write the Excel report: one row per question plus a summary sheet.

    Columns: № | Вопрос | Эталонный ответ | Чанк 1..k | Ответ нейросети | metrics.

    Args:
        items (list[dict[str, Any]]): Items with answers, chunks and metrics.
        path (Path): Output ``.xlsx`` file.
    """
    k = max((len(item.get("contexts", [])) for item in items), default=settings.top_k_results)
    columns = ["№", "Вопрос", "Эталонный ответ"]
    columns += [f"Чанк {i}" for i in range(1, k + 1)]
    columns += ["Ответ нейросети", *REPORT_METRICS]
    widths = [5, 40, 45] + [45] * k + [60] + [14] * len(REPORT_METRICS)

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "RAGAS"
    sheet.append(columns)
    for n, item in enumerate(items, start=1):
        chunks = item.get("contexts", []) + [""] * (k - len(item.get("contexts", [])))
        sheet.append(
            [n, item["question"], item["reference"], *chunks, item.get("answer", "")]
            + [item.get(name) for name in REPORT_METRICS]
        )
    sheet.append(
        ["", "Среднее", "", *[""] * k, ""]
        + [mean([i.get(m) for i in items]) for m in REPORT_METRICS]
    )

    header_fill = PatternFill("solid", fgColor="DDEBF7")
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    for cell in sheet[sheet.max_row]:
        cell.font = Font(bold=True)
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for i, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    sheet.freeze_panes = "C2"

    summary = workbook.create_sheet("Сводка")
    summary.append(["Метрика", "Среднее", "Посчитано вопросов", "Что показывает"])
    for name, description in REPORT_METRICS.items():
        values = [item.get(name) for item in items]
        counted = sum(not is_missing(v) for v in values)
        summary.append([name, mean(values), f"{counted}/{len(items)}", description])
    summary.append([])
    for key, value in [
        ("Дата", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("LLM (ответы)", settings.llm_model),
        ("LLM-судья (RAGAS)", settings.ragas_llm_model),
        ("Эмбеддинги", settings.embedding_model),
        ("CHUNK_SIZE / OVERLAP", f"{settings.chunk_size} / {settings.chunk_overlap}"),
        ("TOP_K_RESULTS", settings.top_k_results),
    ]:
        summary.append([key, value])
    for cell in summary[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    for column, width in zip("ABCD", [22, 28, 20, 65], strict=True):
        summary.column_dimensions[column].width = width

    path.parent.mkdir(exist_ok=True)
    workbook.save(path)
    print(f"\nОтчёт сохранён: {path}")


def main() -> None:
    """Parse arguments, generate answers, compute metrics and export the report."""
    parser = argparse.ArgumentParser(description="Оценка RAG-chain метриками RAGAS")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH, help="файл gold set")
    parser.add_argument("--limit", type=int, help="взять только первые N вопросов")
    parser.add_argument("--export-only", action="store_true", help="только собрать Excel")
    args = parser.parse_args()

    saved = load_results()
    gold = load_gold_set(args.gold)[: args.limit]
    # Keep saved answers/metrics, but take the reference from the gold set (it may be edited)
    items = [{**saved.get(g["question"], {}), **g} for g in gold]

    if not args.export_only and generate_answers(items):
        score_answers(items)

    add_reciprocal_ranks(items)
    export_report(items)
    for name in REPORT_METRICS:
        print(f"{name:<20} {mean([item.get(name) for item in items])}")


if __name__ == "__main__":
    main()
