"""Retriever port in memory, for the lite profile: the chunked docs from one file, BM25 always, dense vectors optional.

The chunk file (JSON lines: id, path, heading, chunk, commit, content) ships with the package, so nothing is indexed at
run time. With ``dense = "off"`` (the default, Angel's D2) retrieval is BM25 alone (``evalkit/adapters/oss/bm25.py``):
no model download. With a model name, the prebuilt vectors file (float16, one row per chunk, same order) is read and
only the question is embedded; the two rankings are fused by RRF as the pgvector adapter does (k = 60, 50 candidates a
half). bge-m3 takes no query or passage prefix; e5 models get theirs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from evalkit.capabilities import Capabilities

REPO = Path(__file__).resolve().parents[3]


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else REPO / p


class MemoryRetriever:
    def __init__(
        self,
        chunks_file: str,
        vectors_file: str = "",
        dense: str = "off",
        rrf_k: str = "60",
        candidates: str = "50",
    ) -> None:
        self.chunks_path, self.vectors_path = (
            _resolve(chunks_file),
            _resolve(vectors_file) if vectors_file else None,
        )
        self.dense = None if dense in ("", "off") else dense
        self.rrf_k, self.candidates = int(rrf_k), int(candidates)
        features = {"bm25", "in_memory"} | (
            {"hybrid_rrf", "local_embeddings"} if self.dense else set()
        )
        self.capabilities = Capabilities(stack="lite", features=frozenset(features))
        self._chunks: list[dict] | None = None
        self._bm25 = None
        self._vectors = None
        self._model = None

    def _prefix(self, kind: str) -> str:
        return f"{kind}: " if self.dense and "e5" in self.dense.lower() else ""

    def _encode(self, texts: list[str], kind: str):
        from sentence_transformers import SentenceTransformer

        if self._model is None:
            self._model = SentenceTransformer(self.dense)
        return self._model.encode(
            [self._prefix(kind) + t for t in texts], normalize_embeddings=True, batch_size=16
        )

    def chunks(self) -> list[dict]:
        if self._chunks is None:
            if not self.chunks_path.is_file():
                self._chunks = []
            else:
                with self.chunks_path.open(encoding="utf-8") as f:
                    self._chunks = [json.loads(line) for line in f]
        return self._chunks

    def index(self, docs: list[dict]) -> dict:
        keep = ("id", "path", "heading", "chunk", "commit", "content")
        self.chunks_path.parent.mkdir(parents=True, exist_ok=True)
        with self.chunks_path.open("w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({k: d[k] for k in keep}, ensure_ascii=False) + "\n")
        self._chunks, self._bm25, self._vectors = None, None, None
        manifest = {
            "chunks_file": str(self.chunks_path.name),
            "chunks": len(docs),
            "dense": self.dense or "off",
        }
        if self.dense and self.vectors_path:
            manifest |= self.write_vectors()
        return manifest

    def _sidecar(self) -> Path:
        return self.vectors_path.with_suffix(".json")

    def chunks_sha256(self) -> str:
        return hashlib.sha256(self.chunks_path.read_bytes()).hexdigest()

    def write_vectors(self) -> dict:
        """Encode the chunks file's passages; a sidecar binds the vectors to that file's bytes."""
        import numpy as np  # only for the optional dense half

        v = self._encode([d["content"] for d in self.chunks()], "passage").astype(np.float16)
        np.save(self.vectors_path, v)
        meta = {"model": self.dense, "rows": int(v.shape[0]), "chunks_sha256": self.chunks_sha256()}
        self._sidecar().write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        return {"vectors_file": self.vectors_path.name, "dimensions": int(v.shape[1])}

    def search(self, question: str, top: int) -> list[dict]:
        from evalkit.adapters.oss.bm25 import BM25

        rows = self.chunks()
        by_id = {r["id"]: r for r in rows}
        if self._bm25 is None:
            self._bm25 = BM25({r["id"]: r["content"] for r in rows})
        by_text = self._bm25.top(question, self.candidates)
        if not self.dense:
            best = by_text[:top]
        else:
            import numpy as np

            if self._vectors is None:
                side = self._sidecar()
                if (
                    side.is_file()
                    and json.loads(side.read_text())["chunks_sha256"] != self.chunks_sha256()
                ):
                    raise RuntimeError(
                        f"{self.vectors_path.name} was built for other chunks: rebuild it"
                    )
                self._vectors = np.load(self.vectors_path).astype(np.float32)
                if len(self._vectors) != len(rows):
                    raise RuntimeError(
                        f"{self.vectors_path.name} has {len(self._vectors)} rows for {len(rows)} chunks"
                    )
            q = self._encode([question], "query")[0]
            order = np.argsort(-(self._vectors @ q), kind="stable")[: self.candidates]
            by_vector = [rows[i]["id"] for i in order]
            score: dict[str, float] = {}
            for ranked in (by_vector, by_text):
                for rank, doc in enumerate(ranked, start=1):
                    score[doc] = score.get(doc, 0.0) + 1.0 / (self.rrf_k + rank)
            best = sorted(score, key=lambda d: (-score[d], d))[:top]
        return [{k: by_id[d][k] for k in ("id", "path", "heading", "content")} for d in best]

    def corpus_commit(self) -> str | None:
        rows = self.chunks()
        return rows[0]["commit"] if rows else None
