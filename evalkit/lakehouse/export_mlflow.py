"""Export the MLflow run record for Databricks: numbers and settings only, never text.

Reads ``mlruns/mlflow.db`` read-only and writes one JSONL file per table into
``evalkit/out/exports/<export_id>/`` plus ``manifest.json``. What leaves the machine is decided here,
by allowlist (docs/INFRASTRUCTURE_DECISIONS.md section 9):

* experiments, runs, metrics, params, tags, registered model versions;
* never the trace tables (``trace_info``, ``spans``, ``assessments``, ...): they can hold prompts
  and poems;
* never the user name, local paths of scripts or artifacts, or the repository URL;
* a param or tag whose value is longer than ``MAX_VALUE_CHARS`` is dropped, so a future run that
  logs text into a param cannot carry it out.

The export id is the first 12 hex digits of the SHA-256 of the exported content, so the same
store gives the same id and a changed store a new one.

    python -m evalkit.lakehouse.export_mlflow [--db mlruns/mlflow.db] [--out evalkit/out/exports]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_VALUE_CHARS = 2048

# Tables read, with the columns that may leave. Anything not named here stays home.
TABLES: dict[str, tuple[str, ...]] = {
    "experiments": ("experiment_id", "name", "lifecycle_stage", "creation_time"),
    "runs": (
        "run_uuid",
        "experiment_id",
        "name",
        "status",
        "start_time",
        "end_time",
        "lifecycle_stage",
    ),
    "metrics": ("run_uuid", "key", "value", "step", "timestamp", "is_nan"),
    "params": ("run_uuid", "key", "value"),
    "tags": ("run_uuid", "key", "value"),
    "model_versions": ("name", "version", "run_id", "current_stage", "creation_time"),
}

# Keys that never leave, whatever their length.
DENY_KEYS = {
    "params": {"output_dir", "data_lineage"},
    "tags": {
        "mlflow.user",
        "mlflow.source.name",
        "mlflow.source.git.repoURL",
        "mlflow.log-model.history",
    },
}


def _rows(con: sqlite3.Connection, table: str, columns: tuple[str, ...]) -> list[dict]:
    cur = con.execute(f"select {', '.join(columns)} from {table}")  # noqa: S608 (fixed names above)
    rows = [dict(zip(columns, r, strict=True)) for r in cur]
    deny = DENY_KEYS.get(table, set())
    if "key" in columns and table in DENY_KEYS:
        rows = [
            r
            for r in rows
            if r["key"] not in deny and len(str(r.get("value") or "")) <= MAX_VALUE_CHARS
        ]
    return rows


def export(db: Path, out_root: Path) -> Path:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        data = {t: _rows(con, t, cols) for t, cols in TABLES.items()}
    finally:
        con.close()
    lines = {
        t: "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows) for t, rows in data.items()
    }
    digest = hashlib.sha256("".join(lines[t] for t in sorted(lines)).encode()).hexdigest()
    export_id = digest[:12]
    out = out_root / export_id
    out.mkdir(parents=True, exist_ok=True)
    for table, text in lines.items():
        (out / f"{table}.jsonl").write_text(text, encoding="utf-8")
    manifest = {
        "export_id": export_id,
        "sha256": digest,
        "source": "mlruns/mlflow.db",
        "rows": {t: len(r) for t, r in data.items()},
        "max_value_chars": MAX_VALUE_CHARS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, default=ROOT / "mlruns" / "mlflow.db")
    ap.add_argument("--out", type=Path, default=ROOT / "evalkit" / "out" / "exports")
    args = ap.parse_args()
    out = export(args.db, args.out)
    print(json.loads((out / "manifest.json").read_text())["rows"], "->", out)


if __name__ == "__main__":
    main()
