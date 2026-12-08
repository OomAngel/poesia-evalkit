"""Evaluate the agent and record the evaluation in MLflow on Databricks.

    python -m evalkit.cli.track evalkit/questions/agent/questions_heldout_2026-12-03b.json [--note "..."]

The same questions, gold answers and scoring as ``evalkit.cli.agent --eval``; in addition:

* one MLflow run per evaluation in the experiment ``poesia-eval-agent`` of the stack's tracker (the
  profile's [tracker]: MLflow on Databricks for azure_dbx, the Veriton's MLflow for oss), with the model
  deployment, the git commit, the question file and its SHA-256, and the SHA-256 of the exact context
  the model saw as parameters;
* ``mlflow.genai.evaluate`` with code-based scorers (correct against the gold answer, tokens,
  seconds, queries, refusals), so each question is a row with its assessments in the Evaluations view;
* a trace per question: the agent's turn, each Azure OpenAI call (``mlflow.openai.autolog``) and each
  SQL tool call with the rows it returned.

What the traces hold: the questions, the context (column names, table meanings, the stored values of
category columns), the SQL and the rows of the allowlisted tables: scores, settings and names already
on Databricks. No poem text exists in these tables.

Needs the ``mlflow`` package (``databricks/environment.yml``); the service image does not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root, for evalkit

import mlflow  # noqa: E402
from mlflow.entities import SpanType  # noqa: E402
from mlflow.genai.scorers import scorer  # noqa: E402

from evalkit import profiles  # noqa: E402
from evalkit.core import agent  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "evalkit" / "out" / "agent_eval"


class TracedWarehouse:
    """Any warehouse, with each query as a TOOL span of the current trace."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.capabilities = inner.capabilities

    def query(self, sql: str) -> tuple[list[str], list[list]]:
        with mlflow.start_span(name="run_sql", span_type=SpanType.TOOL) as span:
            span.set_inputs({"sql": sql})
            cols, rows = self.inner.query(sql)
            span.set_outputs({"columns": cols, "rows": rows})
            return cols, rows

    def columns(self, table: str) -> list[tuple[str, str]]:
        return self.inner.columns(table)


NOT_IN_DATA = "(not in the data)"  # MLflow refuses an expectation without a value


@scorer
def correct(outputs: dict) -> bool:
    """The same verdict as evalkit.core.agent.result_row (one comparison, in one place)."""
    return outputs["correct"]


@scorer
def tokens(outputs: dict) -> int:
    return outputs["tokens"]


@scorer
def seconds(outputs: dict) -> float:
    return outputs["seconds"]


@scorer
def sql_queries(outputs: dict) -> int:
    return outputs["queries"]


@scorer
def refused(outputs: dict) -> int:
    return outputs["refused"]


def _git_commit() -> str:
    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain", "--", "evalkit"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return head + ("-dirty" if dirty else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("questions", type=Path, help="a questions file with gold SQL")
    ap.add_argument("--note", default="", help="a short note on why this evaluation ran")
    ap.add_argument("--stack", default=profiles.default(), help="profile name (oss, azure_dbx)")
    a = ap.parse_args()

    # One question at a time: the deployment's quota is 10K tokens a minute, and latency stays comparable.
    os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
    wh = TracedWarehouse(profiles.build(a.stack, "warehouse"))
    chat = profiles.build(a.stack, "chat")
    tables = agent.describe(wh)
    context = agent.context(wh, tables)
    cases = agent.gold_cases(a.questions, wh)
    by_question = {c["question"]: c for c in cases}

    # The tracker follows the stack; POESIA_TRACKER_STACK records one stack's run on the other's tracker.
    experiment = profiles.build(a.stack, "tracker").activate("poesia-eval-agent")
    mlflow.openai.autolog()

    rows: dict[str, dict] = {}  # by question id: a repeated call replaces, never double-counts

    @mlflow.trace(name="agent", span_type=SpanType.AGENT)
    def predict(question: str) -> dict:
        case = by_question[question]
        r = agent.result_row(case, agent.ask(question, wh, chat, tables))
        rows[case["id"]] = r
        return r

    data = [
        {
            "inputs": {"question": c["question"]},
            "expectations": {"expected": NOT_IN_DATA if c["expected"] is None else c["expected"]},
        }
        for c in cases
    ]
    with mlflow.start_run(run_name=f"{a.questions.stem} {_git_commit()}") as run:
        mlflow.log_params(
            {
                "deployment": chat.model,
                "stack": a.stack,
                "tracker": experiment,
                "git_commit": _git_commit(),
                "questions_file": a.questions.name,
                "questions_sha256": hashlib.sha256(a.questions.read_bytes()).hexdigest(),
                "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
                "warehouse": wh.capabilities.dialect,
            }
        )
        if a.note:
            mlflow.set_tag("note", a.note)
        mlflow.genai.evaluate(
            data=data,
            predict_fn=predict,
            scorers=[correct, tokens, seconds, sql_queries, refused],
        )
        result = agent.summary(chat.model, [rows[c["id"]] for c in cases])
        mlflow.log_metrics(
            {
                "questions": result["questions"],
                "correct_total": result["correct"],
                "tokens_total": result["tokens"],
                "median_seconds_question": result["median_seconds"],
            }
        )
        mlflow.log_dict(result, "evaluation.json")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.questions.stem}_{run.info.run_id}.json"
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "results"} | {"run_id": run.info.run_id}
        )
    )


if __name__ == "__main__":
    main()
