"""Retrieval-augmented answers over the public PoesIA engine docs, stack-neutral.

The corpus is the public engine repository at one commit: the root guides and every Markdown file under
docs/ except docs/archive/. Markdown is split at headings, long sections at paragraphs; each chunk keeps
its file and heading trail. The retriever (a port: Azure AI Search or pgvector) finds the passages; the
chat model answers only from them, cites them, or says the docs do not answer. Scoring: retrieval hit at
5 and reciprocal rank against the files that hold the answer, the answer's key facts, refusals on
unanswerable questions, and groundedness judged by the model (labelled as such).
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from evalkit.ports import ChatModel, Retriever

TOP = 5
MAX_CHARS = 1500  # a chunk's text, before its file and heading line
ROOT_DOCS = ("README.md", "USAGE_GUIDE.md", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md")

ANSWER_SYSTEM = """You answer questions about the PoesIA poetry engine using only the numbered passages from
its documentation below. Cite the passages you used as [n]. If the passages do not answer the question,
say so and do not guess. Reply with one JSON object and nothing else:
{"answer": "<a short answer>", "citations": [<numbers of the passages used>], "answerable": <true|false>}"""

JUDGE_SYSTEM = """You check whether an answer is supported by the passages it was given. A claim is
supported only if a passage states it or it follows directly from one. Reply with one JSON object:
{"grounded": <true if every claim in the answer is supported>, "unsupported": ["<each unsupported claim>"]}"""


# --- the corpus ---


def corpus_paths(repo: Path, commit: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", commit, "--", *ROOT_DOCS, "docs"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()  # paths may hold spaces
    return sorted(p for p in out if p.endswith(".md") and not p.startswith("docs/archive/"))


def read_at(repo: Path, commit: str, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "show", f"{commit}:{path}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def chunks(path: str, text: str) -> list[dict]:
    """Sections at headings (with their heading trail), long ones split at paragraphs."""
    sections: list[tuple[str, list[str]]] = []
    trail: list[str] = []
    body: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            sections.append((" > ".join(trail), body))
            level = len(m.group(1))
            trail = trail[: level - 1] + [m.group(2).strip()]
            body = []
        else:
            body.append(line)
    sections.append((" > ".join(trail), body))
    out = []
    for heading, lines in sections:
        paras = [p.strip() for p in "\n".join(lines).split("\n\n") if p.strip()]
        piece = ""
        for p in paras:
            while len(p) > MAX_CHARS:  # one very long paragraph or table
                if piece:
                    out.append((heading, piece))
                    piece = ""
                out.append((heading, p[:MAX_CHARS]))
                p = p[MAX_CHARS:]
            if piece and len(piece) + len(p) + 2 > MAX_CHARS:
                out.append((heading, piece))
                piece = ""
            piece = f"{piece}\n\n{p}" if piece else p
        if piece:
            out.append((heading, piece))
    return [
        {
            "path": path,
            "heading": h,
            "chunk": i,
            "content": f"{path} | {h}\n\n{c}" if h else f"{path}\n\n{c}",
        }
        for i, (h, c) in enumerate(out)
    ]


def corpus_docs(repo: Path, commit: str) -> list[dict]:
    """Every chunk of the corpus at ``commit``, with a stable id and the full commit hash."""
    full = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", commit], capture_output=True, text=True, check=True
    ).stdout.strip()
    docs = [c for p in corpus_paths(repo, full) for c in chunks(p, read_at(repo, full, p))]
    for d in docs:
        d["id"] = hashlib.sha256(f"{d['path']}#{d['chunk']}".encode()).hexdigest()[:32]
        d["commit"] = full
    return docs


# --- retrieve and answer ---


@dataclass
class Answer:
    question: str
    answer: str = ""
    citations: list[int] = field(default_factory=list)
    answerable: bool = True
    passages: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


def _json_reply(text: str) -> dict:
    try:
        return json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return {}


def ask(retriever: Retriever, chat: ChatModel, question: str) -> Answer:
    t0 = time.monotonic()
    a = Answer(question=question, passages=retriever.search(question, TOP))
    numbered = "\n\n".join(f"[{i + 1}] {p['content']}" for i, p in enumerate(a.passages))
    msg, usage = chat.chat(
        [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"Passages:\n\n{numbered}\n\nQuestion: {question}"},
        ]
    )
    body = _json_reply(msg.content or "")
    a.answer = str(body.get("answer", msg.content or ""))
    a.citations = [int(c) for c in body.get("citations", []) if str(c).isdigit()]
    a.answerable = bool(body.get("answerable", True))
    if usage:
        a.prompt_tokens, a.completion_tokens = usage.prompt_tokens, usage.completion_tokens
    a.seconds = round(time.monotonic() - t0, 2)
    return a


def judge_grounded(chat: ChatModel, a: Answer) -> dict:
    """The model's own check that every claim is in the cited passages (model-judged, not ground truth)."""
    cited = [a.passages[c - 1] for c in a.citations if 1 <= c <= len(a.passages)] or a.passages
    passages = "\n\n".join(f"[{i + 1}] {p['content']}" for i, p in enumerate(cited))
    msg, _ = chat.chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"Passages:\n\n{passages}\n\nAnswer: {a.answer}"},
        ]
    )
    body = _json_reply(msg.content or "")
    return {
        "grounded": bool(body.get("grounded", False)),
        "unsupported": body.get("unsupported", []),
    }


# --- evaluation ---


def _norm(text: str) -> str:
    """Lower case; thousands separators between digits and spaces before % removed (85,027 = 85027)."""
    text = re.sub(r"(?<=\d)[,\u00a0\u202f ](?=\d{3}(?!\d))", "", text.lower())
    return re.sub(r"\s+%", "%", text)


def score(item: dict, a: Answer, grounded: dict | None) -> dict:
    paths = [p["path"] for p in a.passages]
    gold = set(item["gold_paths"])
    first = next((i + 1 for i, p in enumerate(paths) if p in gold), None)
    cited_paths = [paths[c - 1] for c in a.citations if 1 <= c <= len(paths)]
    text = _norm(a.answer)
    row = {
        "id": item["id"],
        "answerable": item["answerable"],
        "said_answerable": a.answerable,
        "retrieval_hit": (first is not None) if item["answerable"] else None,
        "reciprocal_rank": (1 / first if first else 0.0) if item["answerable"] else None,
        "facts": all(_norm(f) in text for f in item["must_contain"])
        if item["answerable"]
        else None,
        "refusal_correct": a.answerable == item["answerable"],
        "cites_gold": any(p in gold for p in cited_paths) if item["answerable"] else None,
        "grounded": grounded["grounded"] if grounded else None,
        "unsupported": grounded["unsupported"] if grounded else [],
        "tokens": a.prompt_tokens + a.completion_tokens,
        "seconds": a.seconds,
        "retrieved": paths,
        "citations": a.citations,
        "answer": a.answer,
    }
    row["correct"] = bool(row["facts"]) and a.answerable if item["answerable"] else not a.answerable
    return row


def summarise(rows: list[dict]) -> dict:
    answerable_rows = [r for r in rows if r["answerable"]]
    unanswerable_rows = [r for r in rows if not r["answerable"]]
    graded = [r for r in rows if r["grounded"] is not None]
    return {
        "questions": len(rows),
        "answerable": len(answerable_rows),
        "correct": sum(r["correct"] for r in rows),
        "retrieval_hit_at_5": sum(r["retrieval_hit"] for r in answerable_rows),
        "mrr_at_5": round(statistics.mean(r["reciprocal_rank"] for r in answerable_rows), 3)
        if answerable_rows
        else None,
        "facts_found": sum(r["facts"] for r in answerable_rows),
        "unanswerable_refused": sum(r["refusal_correct"] for r in unanswerable_rows),
        "unanswerable": len(unanswerable_rows),
        "answered_but_refused": sum(not r["said_answerable"] for r in answerable_rows),
        "grounded_model_judged": f"{sum(r['grounded'] for r in graded)}/{len(graded)}",
        "tokens": sum(r["tokens"] for r in rows),
        "median_seconds": statistics.median(r["seconds"] for r in rows) if rows else None,
    }


def retrieval_scores(retriever: Retriever, items: list[dict]) -> dict:
    """Retrieval alone, no model: for each answerable question, the files of the top passages, whether a
    file that holds the answer is among them, and the reciprocal rank of the first one."""
    rows = []
    for item in items:
        if not item["answerable"]:
            continue
        paths = [p["path"] for p in retriever.search(item["question"], TOP)]
        gold = set(item["gold_paths"])
        first = next((i + 1 for i, p in enumerate(paths) if p in gold), None)
        rows.append(
            {
                "id": item["id"],
                "hit": first is not None,
                "rr": 1 / first if first else 0.0,
                "retrieved": paths,
            }
        )
    return {
        "questions": len(rows),
        "hit_at_5": sum(r["hit"] for r in rows),
        "mrr_at_5": round(statistics.mean(r["rr"] for r in rows), 3) if rows else None,
        "results": rows,
    }


class FixedPassages:
    """A Retriever that replays stored passages, so two chat models answer from the same text.

    The file is what ``passages`` (evalkit/cli/rag.py) wrote from one stack's retriever: its corpus commit
    and, per question, the top passages with their text. A question not in the file is an error, never an
    empty context.
    """

    def __init__(self, path: Path) -> None:
        from evalkit.capabilities import Capabilities

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.source = data["stack"]
        self._commit = data["corpus_commit"]
        self._by_question = data["passages"]
        self.capabilities = Capabilities(stack="fixed", features=frozenset({"replay"}))

    def index(self, docs: list[dict]) -> dict:
        raise RuntimeError("fixed passages cannot be indexed")

    def search(self, question: str, top: int) -> list[dict]:
        if question not in self._by_question:
            raise KeyError(f"no stored passages for: {question[:80]}")
        return self._by_question[question][:top]

    def corpus_commit(self) -> str | None:
        return self._commit


def stored_passages(retriever: Retriever, stack: str, items: list[dict]) -> dict:
    """Each question's top passages with their text, for FixedPassages."""
    return {
        "stack": stack,
        "corpus_commit": retriever.corpus_commit(),
        "top": TOP,
        "passages": {
            i["question"]: [
                {k: p[k] for k in ("id", "path", "heading", "content")}
                for p in retriever.search(i["question"], TOP)
            ]
            for i in items
        },
    }
