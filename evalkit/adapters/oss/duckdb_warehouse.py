"""Warehouse port on DuckDB, over the Delta tables that evalkit/lakehouse/build_local.py builds, or over one Parquet
file a table (the lite profile: no extension, nothing downloaded; `evalkit/lakehouse/export_parquet.py`).

At start the allowlisted tables are copied from their Delta folders into memory; then external access
is switched off and the configuration locked, so no query the model writes can read a file, attach a
database or load an extension. Values come back as strings (None stays None), like the Databricks
statement API, so the model and the scorer see the same thing on both stacks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evalkit.capabilities import Capabilities
from evalkit.core.sql_guard import ALLOWED_TABLES

REPO = Path(__file__).resolve().parents[3]


class DuckDBWarehouse:
    capabilities = Capabilities(stack="oss", dialect="DuckDB SQL", features=frozenset({"local"}))

    def __init__(self, delta_dir: str, table_format: str = "delta") -> None:
        import duckdb

        if table_format not in ("delta", "parquet"):
            raise ValueError(f"table_format {table_format!r}: delta or parquet")
        root = Path(delta_dir)
        root = root if root.is_absolute() else REPO / root
        self.con = duckdb.connect(":memory:")
        if table_format == "delta":
            self.con.execute("LOAD delta")
        for t in sorted(ALLOWED_TABLES):
            if table_format == "parquet":
                path = root / f"{t}.parquet"
                if not path.is_file():
                    raise SystemExit(
                        f"no Parquet table {path}; write it with evalkit/lakehouse/export_parquet.py"
                    )
                self.con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet(?)", [str(path)])  # noqa: S608 (t from ALLOWED_TABLES)
                continue
            path = root / t
            if not path.is_dir():
                raise SystemExit(
                    f"no Delta table {path}; build it with evalkit/lakehouse/build_local.py"
                )
            self.con.execute(f"CREATE TABLE {t} AS SELECT * FROM delta_scan(?)", [str(path)])  # noqa: S608 (t from ALLOWED_TABLES)
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET lock_configuration = true")

    def query(self, sql: str) -> tuple[list[str], list[list[Any]]]:
        import duckdb

        try:
            cur = self.con.execute(sql)
        except duckdb.Error as err:
            raise RuntimeError(str(err)) from err
        cols = [d[0] for d in cur.description]
        rows = [[None if v is None else str(v) for v in row] for row in cur.fetchall()]
        return cols, rows

    def columns(self, table: str) -> list[tuple[str, str]]:
        cur = self.con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = ? ORDER BY ordinal_position",
            [table],
        )
        return [(name, kind.lower()) for name, kind in cur.fetchall()]
