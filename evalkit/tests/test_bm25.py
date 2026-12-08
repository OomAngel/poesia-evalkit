"""BM25 against scores computed by hand from Lucene's formula."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root

from evalkit.adapters.oss.bm25 import BM25, tokens  # noqa: E402

DOCS = {
    "a": "the cat sat on the mat",
    "b": "the dog sat",
    "c": "Groq serves Llama on its free tier",
}


def test_tokens_are_lower_case_word_runs_in_any_script() -> None:
    assert tokens("Groq's FREE tier, 30 req/min; año") == [
        "groq",
        "s",
        "free",
        "tier",
        "30",
        "req",
        "min",
        "año",
    ]


def test_score_matches_the_formula_by_hand() -> None:
    bm = BM25(DOCS)
    n, avgdl = 3, (6 + 3 + 7) / 3
    idf_cat = math.log(1 + (n - 1 + 0.5) / (1 + 0.5))
    expected = idf_cat * 1 / (1 + 1.2 * (1 - 0.75 + 0.75 * 6 / avgdl))
    assert math.isclose(bm.score("cat", "a"), expected)
    idf_the = math.log(1 + (n - 2 + 0.5) / (2 + 0.5))
    expected_the = idf_the * 2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 6 / avgdl))
    assert math.isclose(bm.score("the", "a"), expected_the)


def test_rare_words_outweigh_common_ones() -> None:
    bm = BM25(DOCS)
    assert bm.top("the groq", 3)[0] == "c"
    assert bm.top("sat cat", 3)[0] == "a"


def test_no_match_gives_no_result() -> None:
    assert BM25(DOCS).top("zebra", 5) == []
