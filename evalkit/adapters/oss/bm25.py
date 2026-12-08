"""Okapi BM25 in plain Python, as Lucene (and so Azure AI Search) scores it.

Parameters are Lucene's and Azure AI Search's defaults, k1 = 1.2 and b = 0.75, fixed before any
measurement. Lucene's form since 8.0, without the constant (k1 + 1) factor, which does not change ranking:

    idf(t)      = ln(1 + (N - n(t) + 0.5) / (n(t) + 0.5))
    score(d, q) = sum over query tokens t of  idf(t) * tf(t, d) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

Tokens are lower-cased runs of Unicode word characters, close to Azure's standard analyzer (no stemming,
no stop words: the idf makes common words weigh little). A repeated query word counts once per repeat,
as Lucene sums one term clause per occurrence.
"""

from __future__ import annotations

import math
import re
from collections import Counter

K1 = 1.2
B = 0.75
_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = K1, b: float = B) -> None:
        self.k1, self.b = k1, b
        self.tf = {doc_id: Counter(tokens(text)) for doc_id, text in docs.items()}
        self.length = {doc_id: sum(c.values()) for doc_id, c in self.tf.items()}
        self.n = len(self.tf)
        self.avgdl = sum(self.length.values()) / self.n if self.n else 0.0
        df: Counter = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        self.idf = {t: math.log(1 + (self.n - k + 0.5) / (k + 0.5)) for t, k in df.items()}

    def score(self, query: str, doc_id: str) -> float:
        tf, dl = self.tf[doc_id], self.length[doc_id]
        norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
        return sum(
            self.idf[t] * tf[t] / (tf[t] + norm) for t in tokens(query) if t in tf and t in self.idf
        )

    def top(self, query: str, k: int) -> list[str]:
        """The ``k`` best documents with a positive score, best first; ties by id for a stable order."""
        terms = set(tokens(query))
        candidates = [d for d, tf in self.tf.items() if terms & tf.keys()]
        scored = [(self.score(query, d), d) for d in candidates]
        return [d for s, d in sorted(scored, key=lambda x: (-x[0], x[1])) if s > 0][:k]
