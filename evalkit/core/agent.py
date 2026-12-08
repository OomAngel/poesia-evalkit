"""The evaluation agent: questions about PoesIA's model evaluations, answered with read-only SQL.

The model gets one tool, ``run_sql``: a read-only query over the evaluation tables, checked by
``sql_guard`` before it runs on whatever Warehouse the profile provides. The answer carries the queries
that actually ran and their row counts, recorded by this program, not reported by the model. Nothing
here knows which stack it runs on: the warehouse and the chat model come in through the ports.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from evalkit.core import sql_guard
from evalkit.ports import ChatModel, Warehouse

MAX_TOOL_ROUNDS = 6
SYSTEM = """You answer questions about the evaluation of PoesIA's poetry models, using only the
results of SQL queries you run with the run_sql tool. Tables ({dialect}; name
them without a schema):
{tables}
Metre pass rate and rhyme accuracy are the share of lines (0 to 1) that pass PoesIA's deterministic
checks; poems is how many poems the run scored. Before you count, check what one row of the table is
and count the thing the question names (runs, languages, logged points), not rows. Rules: run a query
for every number you state; if the data cannot answer, say so. Finish with one JSON object and nothing else:
{{"answer": "<one or two sentences>", "value": <the single number or short text the question asks
for, or null>}}"""
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Run one read-only SELECT over the allowed tables; returns columns and rows.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    }
]


@dataclass
class Answer:
    question: str
    answer: str
    value: object
    queries: list[dict] = field(default_factory=list)
    refused: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


# What each table means, what one row is (its grain), and the category columns whose stored values
# the model must use. Counting rows of a table whose grain is finer than a run is not counting runs.
MEANING = {
    "gold_eval_by_language": "the last logged quality scores. One row = one evaluation run in one "
    "language, so a run evaluated in two languages has two rows; count runs with count(DISTINCT run_id)",
    "gold_training_curves": "training metrics. One row = one logged point (run, key, step); step is the "
    "trainer's step index, not a count, so the number of logged points is count(*). Key 'loss' is the "
    "per-step training loss; 'train_loss' is the trainer's end-of-run average",
    "gold_quality": "the data checks of this pipeline. One row = one source table: rows that passed or "
    "were rejected; not human ratings",
    "silver_runs": "every MLflow run with its settings. One row = one run",
}
CATEGORIES = {
    "gold_eval_by_language": ("language",),
    "gold_training_curves": ("key",),
    "gold_quality": ("table",),
    "silver_runs": ("experiment", "experiment_id", "status"),
}


def describe(wh: Warehouse) -> str:
    """The schema context the model sees: columns, meanings and stored category values per table."""
    lines = []
    for t in sorted(sql_guard.ALLOWED_TABLES):
        cols = ", ".join(f"{name} {kind}" for name, kind in wh.columns(t))
        lines.append(f"- {t}({cols}): {MEANING[t]}.")
        for c in CATEGORIES[t]:
            _, vals = wh.query(f"SELECT DISTINCT `{c}` FROM {t} ORDER BY 1 LIMIT 30")  # noqa: S608 (fixed names above)
            lines.append(f"    {c} values: " + ", ".join(repr(v[0]) for v in vals))
    lines.append(
        "Languages are stored as codes: es Spanish, en English, it Italian, de German, fr French."
    )
    lines.append("No table holds human ratings or reader opinions.")
    return "\n".join(lines)


def context(wh: Warehouse, tables: str) -> str:
    """The system prompt for ``wh``: its SQL dialect and the schema context from ``describe``."""
    return SYSTEM.format(tables=tables, dialect=wh.capabilities.dialect)


NOTHING_MATCHED = (
    "nothing matched: before you answer 0 or none, check that each filter uses the right column and a "
    "value listed for it in the schema"
)


def matched_nothing(rows: list[list]) -> bool:
    """No rows, or one row of zeros and nulls (a count or sum over nothing)."""
    if not rows:
        return True
    return len(rows) == 1 and all(v is None or str(v).strip() in ("0", "0.0") for v in rows[0])


def ask(question: str, wh: Warehouse, chat: ChatModel, tables: str) -> Answer:
    out = Answer(question=question, answer="", value=None)
    messages: list[dict] = [
        {"role": "system", "content": context(wh, tables)},
        {"role": "user", "content": question},
    ]
    t0 = time.monotonic()
    for _ in range(MAX_TOOL_ROUNDS + 1):
        msg, usage = chat.chat(messages, TOOLS, temperature=0)
        if usage:
            out.prompt_tokens += usage.prompt_tokens
            out.completion_tokens += usage.completion_tokens
        if not msg.tool_calls:
            text = (msg.content or "").strip()
            try:
                body = json.loads(text[text.index("{") : text.rindex("}") + 1])
                out.answer, out.value = str(body.get("answer", "")), body.get("value")
            except ValueError:
                out.answer = text
            break
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            proposed = json.loads(call.function.arguments or "{}").get("sql", "")
            try:
                sql = sql_guard.check(proposed)
                cols, rows = wh.query(sql)
                out.queries.append({"sql": sql, "rows": len(rows)})
                result: dict = {"columns": cols, "rows": rows}
                if matched_nothing(rows):
                    result["note"] = NOTHING_MATCHED
                content = json.dumps(result)
            except (sql_guard.Refused, RuntimeError) as err:
                out.refused.append({"sql": proposed, "reason": str(err)})
                content = json.dumps({"error": str(err)})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
    else:
        out.answer = f"no answer within {MAX_TOOL_ROUNDS} tool rounds"
    out.seconds = round(time.monotonic() - t0, 2)
    return out


def _same(a: object, b: object) -> bool:
    try:
        fa, fb = float(a), float(b)  # type: ignore[arg-type]
        return math.isclose(fa, fb, rel_tol=1e-3, abs_tol=1e-3)
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


def gold_cases(path: Path, wh: Warehouse) -> list[dict]:
    """The questions of ``path`` with the answer each question's own SQL gives, computed without the model."""
    cases = []
    for q in json.loads(path.read_text(encoding="utf-8")):
        _, rows = wh.query(sql_guard.check(q["gold_sql"]))
        cases.append(
            {"id": q["id"], "question": q["question"], "expected": rows[0][0] if rows else None}
        )
    return cases


def result_row(case: dict, a: Answer) -> dict:
    return {
        "id": case["id"],
        "expected": case["expected"],
        "got": a.value,
        "correct": _same(a.value, case["expected"]),
        "queries": len(a.queries),
        "sql": [q["sql"] for q in a.queries],
        "refused": len(a.refused),
        "tokens": a.prompt_tokens + a.completion_tokens,
        "seconds": a.seconds,
        "answer": a.answer,
    }


def summary(deployment: str, results: list[dict]) -> dict:
    n = len(results)
    return {
        "deployment": deployment,
        "questions": n,
        "correct": sum(r["correct"] for r in results),
        "tokens": sum(r["tokens"] for r in results),
        "median_seconds": sorted(r["seconds"] for r in results)[n // 2] if n else None,
        "results": results,
    }


def evaluate(path: Path, wh: Warehouse, chat: ChatModel, tables: str) -> dict:
    """Score the agent against answers computed directly by each question's own SQL."""
    results = [result_row(c, ask(c["question"], wh, chat, tables)) for c in gold_cases(path, wh)]
    return summary(chat.model, results)
