"""What leaves the machine, and what the tables do with bad rows.

Run in the ``lakehouse`` env (Java 21, PySpark and delta-spark; CI: evalkit/requirements-ci.txt):
    conda run -n lakehouse python -m pytest evalkit/tests -q
The Spark tests skip where PySpark is not installed (the ``poesia`` env).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root, for evalkit

from evalkit.lakehouse import export_mlflow  # noqa: E402
from evalkit.tests.synthetic_store import POEM, store  # noqa: E402


def test_export_carries_no_text_and_no_private_fields(tmp_path: Path) -> None:
    out = export_mlflow.export(store(tmp_path), tmp_path / "out")
    exported = "".join(p.read_text() for p in out.glob("*.jsonl"))
    assert POEM not in exported  # neither the trace table nor the over-long param
    for private in ("someuser", "/home/", "github.com", "output_dir"):
        assert private not in exported
    assert not (out / "spans.jsonl").exists()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["rows"]["params"] == 2  # base_model, seed
    assert manifest["rows"]["tags"] == 1  # the commit


def test_export_id_is_stable(tmp_path: Path) -> None:
    db = store(tmp_path)
    assert (
        export_mlflow.export(db, tmp_path / "a").name
        == export_mlflow.export(db, tmp_path / "b").name
    )


def test_tables_reject_bad_rows_and_pivot_the_last_value(spark, tmp_path: Path) -> None:
    from evalkit.core import tables as poesia_tables

    out = export_mlflow.export(store(tmp_path), tmp_path / "out")
    t = poesia_tables.build_all(spark, str(out.parent), out.name)

    reasons = sorted(r.reason for r in t["silver_rejects"].collect())
    assert reasons == ["metric of an unknown run", "value is not a number"]
    q = {r.table: (r.passed, r.rejected) for r in t["gold_quality"].collect()}
    assert q == {"runs": (1, 0), "metrics": (5, 2)}

    (row,) = t["gold_eval_by_language"].collect()
    assert (row.language, row.metre_pass_rate, row.rhyme_accuracy, row.poems) == (
        "es",
        0.75,
        0.4,
        18,
    )
    assert (row.experiment, row.base_model, row.git_commit) == (
        "poesia-evaluation",
        "Qwen/Qwen3-4B",
        "abc123",
    )
    assert t["gold_training_curves"].count() == 1  # the one valid loss point
