"""Chunking and scoring of the docs RAG (no Azure needed)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root

from evalkit.core import rag  # noqa: E402

DOC = (
    """# Title
Intro line.

## Install
Run `make run`.

```bash
# not a heading inside code
echo hi
```

### Details
"""
    + ("word " * 400 + "\n\n") * 2
)


def test_chunks_keep_file_and_heading_trail_and_ignore_hashes_in_code() -> None:
    cs = rag.chunks("docs/X.md", DOC)
    heads = [c["heading"] for c in cs]
    assert heads[0] == "Title"
    assert "Title > Install" in heads
    assert "Title > Install > Details" in heads
    assert not any("not a heading" in h for h in heads)
    assert all(c["content"].startswith("docs/X.md | ") for c in cs)


def test_long_sections_split_under_the_cap() -> None:
    cs = rag.chunks("a.md", DOC)
    assert all(len(c["content"]) <= rag.MAX_CHARS + 200 for c in cs)
    assert sum(c["heading"] == "Title > Install > Details" for c in cs) >= 2


def _answer(text: str, answerable: bool, paths: list[str], citations: list[int]) -> rag.Answer:
    return rag.Answer(
        question="q",
        answer=text,
        answerable=answerable,
        citations=citations,
        passages=[
            {"path": p, "heading": "", "content": "", "id": str(i)} for i, p in enumerate(paths)
        ],
    )


def test_score_answerable_needs_facts_and_ranks_the_first_gold_file() -> None:
    item = {"id": "x", "answerable": True, "gold_paths": ["docs/B.md"], "must_contain": ["Groq"]}
    row = rag.score(item, _answer("It uses groq.", True, ["docs/A.md", "docs/B.md"], [2]), None)
    assert (
        row["correct"]
        and row["retrieval_hit"]
        and row["reciprocal_rank"] == 0.5
        and row["cites_gold"]
    )
    row = rag.score(item, _answer("It uses Ollama.", True, ["docs/A.md"], [1]), None)
    assert not row["correct"] and not row["retrieval_hit"] and row["reciprocal_rank"] == 0.0


def test_score_unanswerable_is_correct_only_when_refused() -> None:
    item = {"id": "y", "answerable": False, "gold_paths": [], "must_contain": []}
    assert rag.score(item, _answer("The docs do not say.", False, ["docs/A.md"], []), None)[
        "correct"
    ]
    assert not rag.score(item, _answer("It costs 5 euros.", True, ["docs/A.md"], [1]), None)[
        "correct"
    ]


def test_numbers_match_with_or_without_thousands_separators() -> None:
    assert rag._norm("85,027 poems, 48 %") == "85027 poems, 48%"
    assert rag._norm("85 027") == rag._norm("85027") == rag._norm("85,027")
    assert rag._norm("4.15") == "4.15" and rag._norm("1,5") == "1,5"
