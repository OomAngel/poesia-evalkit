"""Retriever port on PostgreSQL + pgvector (the Veriton): hybrid keyword + vector, fused by RRF.

Two ranked lists of up to ``candidates`` chunks each: BM25 over the chunk texts (``bm25.py``, Lucene's
formula and Azure AI Search's defaults, built in memory from the rows in Postgres, once per process) and
cosine distance over multilingual-e5-small embeddings (``query: `` and ``passage: `` prefixes,
normalised), computed locally. Reciprocal rank fusion with k = 60, Azure's value.

Until 2026-12-04 the keyword half was Postgres full-text search ('simple' configuration, words joined by
OR, ranked by ts_rank_cd). It has no inverse document frequency, so common words weighed as much as rare
ones: alone it found the answer file for 5 of 15 questions where the vector half found 14, and fusing it
in lowered the result (decision record section 12). BM25 replaced it; Postgres keeps the texts and vectors.
"""

from __future__ import annotations

from pathlib import Path

from evalkit.capabilities import Capabilities


class PgVectorRetriever:
    capabilities = Capabilities(
        stack="oss", features=frozenset({"hybrid_rrf", "bm25", "local_embeddings"})
    )

    def __init__(
        self,
        host: str,
        port: str,
        user: str,
        database: str,
        password_file: str,
        model: str,
        table: str = "poesia_docs",
        rrf_k: str = "60",
        candidates: str = "50",
    ) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        password = Path(password_file).expanduser().read_text(encoding="utf-8").strip()
        self.con = psycopg.connect(
            host=host,
            port=int(port),
            user=user,
            dbname=database,
            password=password,
            autocommit=True,
        )
        self.con.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.con)
        if not table.isidentifier():
            raise ValueError(f"table name {table!r}")
        self.table, self.model_name = table, model
        self.rrf_k, self.candidates = int(rrf_k), int(candidates)
        self._model = None
        self._bm25 = None

    def _encode(self, texts: list[str], kind: str):
        from sentence_transformers import SentenceTransformer

        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model.encode(
            [f"{kind}: {t}" for t in texts], normalize_embeddings=True, batch_size=32
        )

    def index(self, docs: list[dict]) -> dict:
        vectors = self._encode([d["content"] for d in docs], "passage")
        dim = len(vectors[0])
        t = self.table
        with self.con.transaction():
            self.con.execute(f"DROP TABLE IF EXISTS {t}")
            self.con.execute(
                f"CREATE TABLE {t} (id text PRIMARY KEY, path text, heading text, chunk int, "
                f"commit text, content text, embedding vector({dim}))"
            )
            with self.con.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {t} (id, path, heading, chunk, commit, content, embedding) "  # noqa: S608 (fixed table name)
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    [
                        (d["id"], d["path"], d["heading"], d["chunk"], d["commit"], d["content"], v)
                        for d, v in zip(docs, vectors, strict=True)
                    ],
                )
            self.con.execute(f"CREATE INDEX ON {t} USING hnsw (embedding vector_cosine_ops)")
        self._bm25 = None  # rebuilt from the new rows on the next search
        return {"table": t, "chunks": len(docs), "embedding": self.model_name, "dimensions": dim}

    def search(self, question: str, top: int) -> list[dict]:
        t, n = self.table, self.candidates
        q = self._encode([question], "query")[0]
        by_vector = [
            r[0]
            for r in self.con.execute(
                f"SELECT id FROM {t} ORDER BY embedding <=> %s LIMIT %s",  # noqa: S608 (fixed table name)
                (q, n),
            ).fetchall()
        ]
        by_text = self._keyword_index().top(question, n)
        score: dict[str, float] = {}
        for ranked in (by_vector, by_text):
            for rank, doc in enumerate(ranked, start=1):
                score[doc] = score.get(doc, 0.0) + 1.0 / (self.rrf_k + rank)
        best = sorted(score, key=lambda d: (-score[d], d))[:top]
        rows = {
            r[0]: r
            for r in self.con.execute(
                f"SELECT id, path, heading, content FROM {t} WHERE id = ANY(%s)",  # noqa: S608 (fixed table name)
                (best,),
            ).fetchall()
        }
        return [dict(zip(("id", "path", "heading", "content"), rows[d], strict=True)) for d in best]

    def _keyword_index(self):
        from evalkit.adapters.oss.bm25 import BM25

        if self._bm25 is None:
            rows = self.con.execute(f"SELECT id, content FROM {self.table}").fetchall()  # noqa: S608
            self._bm25 = BM25(dict(rows))
        return self._bm25

    def corpus_commit(self) -> str | None:
        exists = self.con.execute("SELECT to_regclass(%s)", (self.table,)).fetchone()[0]
        if not exists:
            return None
        row = self.con.execute(f"SELECT commit FROM {self.table} LIMIT 1").fetchone()  # noqa: S608
        return row[0] if row else None
