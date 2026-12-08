"""Answer questions about PoesIA's engine from its public docs, on either stack.

The method lives in ``evalkit.core.rag``; this is its command line. A profile picks the retriever, the
chat model and the tracker (``evalkit/profiles/<name>.toml``): Azure AI Search, Azure OpenAI and MLflow on
Databricks (azure_dbx), or pgvector on the Veriton with local multilingual-e5-small embeddings, a local
OpenAI-compatible model and the Veriton's MLflow (oss). One port can come from the other stack with
POESIA_<PORT>_STACK, for example POESIA_CHAT_STACK=azure_dbx.

    python -m evalkit.cli.rag --stack oss index --repo ~/dev/poesia --commit 34762ff
    python -m evalkit.cli.rag --stack azure_dbx ask "How do I run the engine locally?"
    python -m evalkit.cli.rag --stack oss retrieval evalkit/questions/rag/questions_heldout_2026-12-03.json
    python -m evalkit.cli.rag --stack azure_dbx eval evalkit/questions/rag/questions_heldout_2026-12-03.json --note "..."

``retrieval`` scores retrieval alone (no model): hit at 5 and reciprocal rank on the answerable questions.
The corpus is the public engine repository (OomAngel/poesia) at one commit; nothing private and no poem
file is indexed. azure_dbx needs AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT and RAG_SEARCH_ENDPOINT
and an Azure sign-in; oss needs the Veriton tunnel (deploy/veriton/evalkit.sh tunnel).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # the repository root, for evalkit

from evalkit import profiles  # noqa: E402
from evalkit.core import rag  # noqa: E402

OUT = REPO / "evalkit" / "out" / "rag"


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


def build_index(stack: str, repo: Path, commit: str) -> dict:
    docs = rag.corpus_docs(repo, commit)
    manifest = profiles.build(stack, "retriever").index(docs) | {
        "stack": stack,
        "commit": docs[0]["commit"],
        "files": len({d["path"] for d in docs}),
        "characters": sum(len(d["content"]) for d in docs),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"index_{stack}_{docs[0]['commit'][:7]}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def evaluate(
    stack: str, path: Path, note: str, passages: Path | None = None, judge: bool = True
) -> dict:
    import mlflow
    from mlflow.entities import SpanType
    from mlflow.genai.scorers import scorer

    os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
    items = json.loads(path.read_text(encoding="utf-8"))
    by_q = {i["question"]: i for i in items}
    # --passages: every model answers from the same stored passages (layer 2 of a paired comparison)
    retriever = rag.FixedPassages(passages) if passages else profiles.build(stack, "retriever")
    chat = profiles.build(stack, "chat")
    profiles.build(stack, "tracker").activate("poesia-docs-rag")
    mlflow.openai.autolog()
    rows: dict[str, dict] = {}

    @mlflow.trace(name="rag", span_type=SpanType.CHAIN)
    def predict(question: str) -> dict:
        item = by_q[question]
        with mlflow.start_span(name="answer", span_type=SpanType.AGENT):
            a = rag.ask(retriever, chat, question)
        with mlflow.start_span(name="retrieved", span_type=SpanType.RETRIEVER) as span:
            span.set_outputs([{"path": p["path"], "heading": p["heading"]} for p in a.passages])
        grounded = None
        if judge and a.answerable and a.answer:
            with mlflow.start_span(name="groundedness_judge", span_type=SpanType.EVALUATOR):
                grounded = rag.judge_grounded(chat, a)
        rows[item["id"]] = rag.score(item, a, grounded)
        return rows[item["id"]]

    def num(key: str):
        @scorer(name=key)
        def s(outputs: dict):
            v = outputs[key]
            return None if v is None else float(v)

        return s

    data = [
        {
            "inputs": {"question": i["question"]},
            "expectations": {
                "gold": ", ".join(i["gold_paths"] + i["must_contain"]) or "(not in the docs)"
            },
        }
        for i in items
    ]
    commit = _git_commit()
    with mlflow.start_run(run_name=f"{path.stem} {stack} {commit}") as run:
        mlflow.log_params(
            {
                "stack": stack,
                "deployment": chat.model,
                "retriever": type(retriever).__name__
                + (f"({retriever.source})" if passages else ""),
                "passages_sha256": hashlib.sha256(passages.read_bytes()).hexdigest()
                if passages
                else "",
                "judge": judge,
                "top": rag.TOP,
                "max_chars": rag.MAX_CHARS,
                "git_commit": commit,
                "corpus_commit": retriever.corpus_commit(),
                "questions_file": path.name,
                "questions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "prompt_sha256": hashlib.sha256(
                    (rag.ANSWER_SYSTEM + rag.JUDGE_SYSTEM).encode()
                ).hexdigest(),
            }
        )
        if note:
            mlflow.set_tag("note", note)
        mlflow.genai.evaluate(
            data=data,
            predict_fn=predict,
            scorers=[
                num(k)
                for k in (
                    "correct",
                    "retrieval_hit",
                    "reciprocal_rank",
                    "facts",
                    "refusal_correct",
                    "cites_gold",
                    "grounded",
                    "tokens",
                    "seconds",
                )
            ],
        )
        ordered = [rows[i["id"]] for i in items]
        summary = rag.summarise(ordered)
        mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})
        mlflow.log_dict({"summary": summary, "results": ordered}, "evaluation.json")
    OUT.mkdir(parents=True, exist_ok=True)
    layer = "fixed" if passages else "e2e"
    (OUT / f"{path.stem}_{stack}_{layer}_{run.info.run_id}.json").write_text(
        json.dumps({"summary": summary, "results": ordered}, indent=2), encoding="utf-8"
    )
    return summary | {"run_id": run.info.run_id}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stack", default=profiles.default(), help="profile name (oss, azure_dbx)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p = sub.add_parser("ask")
    p.add_argument("question")
    p = sub.add_parser("retrieval")
    p.add_argument("questions", type=Path)
    p = sub.add_parser("passages", help="store each question's top passages, for eval --passages")
    p.add_argument("questions", type=Path)
    p = sub.add_parser("eval")
    p.add_argument("questions", type=Path)
    p.add_argument("--note", default="")
    p.add_argument(
        "--passages", type=Path, help="answer from these stored passages, not the retriever"
    )
    p.add_argument("--no-judge", action="store_true", help="skip the model's groundedness check")
    a = ap.parse_args()
    if a.cmd == "index":
        print(json.dumps(build_index(a.stack, a.repo, a.commit), indent=2))
    elif a.cmd == "ask":
        r = rag.ask(
            profiles.build(a.stack, "retriever"), profiles.build(a.stack, "chat"), a.question
        )
        print(
            json.dumps(
                r.__dict__ | {"passages": [(p["path"], p["heading"]) for p in r.passages]}, indent=2
            )
        )
    elif a.cmd == "retrieval":
        items = json.loads(a.questions.read_text(encoding="utf-8"))
        out = rag.retrieval_scores(profiles.build(a.stack, "retriever"), items)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"retrieval_{a.stack}_{a.questions.stem}.json").write_text(
            json.dumps(out, indent=2), encoding="utf-8"
        )
        print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=2))
    elif a.cmd == "passages":
        items = json.loads(a.questions.read_text(encoding="utf-8"))
        out = rag.stored_passages(profiles.build(a.stack, "retriever"), a.stack, items)
        OUT.mkdir(parents=True, exist_ok=True)
        dest = OUT / f"passages_{a.stack}_{a.questions.stem}.json"
        dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(dest, hashlib.sha256(dest.read_bytes()).hexdigest())
    else:
        print(
            json.dumps(evaluate(a.stack, a.questions, a.note, a.passages, not a.no_judge), indent=2)
        )


if __name__ == "__main__":
    main()
