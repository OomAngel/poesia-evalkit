"""Write the four allowlisted tables as one Parquet file each, for the lite profile.

    python -m evalkit.lakehouse.export_parquet [--from evalkit/out/delta] [--to evalkit/data/lite/tables]

Only the tables the agent may query (``evalkit.core.sql_guard.ALLOWED_TABLES``: scores, settings, model and run names;
no poem text, docs/INFRASTRUCTURE_DECISIONS.md section 9) are written. Rows are ordered by every column, so the same
Delta tables give byte-comparable files. Reads Delta with DuckDB's delta extension (at build time only); the lite
profile then reads the Parquet files with DuckDB alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # the repository root, for evalkit

from evalkit.core.sql_guard import ALLOWED_TABLES  # noqa: E402


def export(src: Path, dst: Path) -> dict[str, int]:
    import duckdb

    con = duckdb.connect(":memory:")
    con.execute("LOAD delta")
    dst.mkdir(parents=True, exist_ok=True)
    rows = {}
    for t in sorted(ALLOWED_TABLES):
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM delta_scan(?)", [str(src / t)])  # noqa: S608 (t from ALLOWED_TABLES)
        cols = ", ".join(f'"{c[0]}"' for c in con.execute(f"DESCRIBE {t}").fetchall())  # noqa: S608
        out = dst / f"{t}.parquet"
        con.execute(f"COPY (SELECT * FROM {t} ORDER BY {cols}) TO '{out}' (FORMAT parquet)")  # noqa: S608
        rows[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]  # noqa: S608
    source = src.resolve().relative_to(REPO) if src.resolve().is_relative_to(REPO) else src.name
    (dst / "manifest.json").write_text(
        json.dumps({"source": str(source), "rows": rows}, indent=1) + "\n"
    )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="src", type=Path, default=REPO / "evalkit" / "out" / "delta")
    ap.add_argument(
        "--to", dest="dst", type=Path, default=REPO / "evalkit" / "data" / "lite" / "tables"
    )
    a = ap.parse_args()
    print(export(a.src, a.dst))


if __name__ == "__main__":
    main()
