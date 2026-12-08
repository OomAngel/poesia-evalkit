"""What every Warehouse adapter must do, run against each one.

DuckDB runs always (it needs the local Delta tables from evalkit/lakehouse/build_local.py, else it is skipped).
Databricks runs only with POESIA_TEST_PAID=1, since it needs the network and a signed-in CLI profile.
With both, the gold answer of every question in every frozen question set must be the same on both.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from evalkit import profiles  # noqa: E402
from evalkit.core import agent, sql_guard  # noqa: E402

PAID = os.environ.get("POESIA_TEST_PAID") == "1"
QUESTION_SETS = sorted((REPO / "evalkit" / "questions" / "agent").glob("questions*.json"))
DELTA = REPO / os.environ.get("POESIA_DELTA_DIR", "evalkit/out/delta")


@pytest.fixture(scope="module", params=["oss", "azure_dbx", "lite"])
def warehouse(request):
    if request.param == "oss" and not (DELTA / "gold_quality").is_dir():
        pytest.skip(f"no local Delta tables in {DELTA}")
    if request.param == "azure_dbx" and not PAID:
        pytest.skip("paid stack: set POESIA_TEST_PAID=1")
    return profiles.build(request.param, "warehouse")


def test_values_come_back_as_strings_or_none(warehouse) -> None:
    cols, rows = warehouse.query(
        "SELECT run_id, poems, started_at FROM gold_eval_by_language LIMIT 5"
    )
    assert cols == ["run_id", "poems", "started_at"]
    assert rows and all(v is None or isinstance(v, str) for row in rows for v in row)


def test_every_allowed_table_has_its_columns(warehouse) -> None:
    for t in sql_guard.ALLOWED_TABLES:
        names = [name for name, _ in warehouse.columns(t)]
        assert names and len(names) == len(set(names))
    assert "run_id" in [n for n, _ in warehouse.columns("gold_eval_by_language")]


def test_a_refused_statement_raises_runtime_error(warehouse) -> None:
    with pytest.raises(RuntimeError):
        warehouse.query("SELECT no_such_column FROM gold_quality")


def test_the_schema_context_names_every_table(warehouse) -> None:
    text = agent.describe(warehouse)
    assert all(f"- {t}(" in text for t in sql_guard.ALLOWED_TABLES)


def test_lite_tables_are_shipped_and_give_the_delta_gold_answers() -> None:
    """The lite profile reads the committed Parquet tables; where the Delta tables exist, every gold answer agrees."""
    lite = profiles.build("lite", "warehouse")
    assert lite.query("SELECT count(*) FROM silver_runs")[1][0][0] != "0"
    if not (DELTA / "gold_quality").is_dir():
        return
    oss = profiles.build("oss", "warehouse")
    count = "SELECT count(*) FROM {}"
    if any(
        oss.query(count.format(t)) != lite.query(count.format(t)) for t in sql_guard.ALLOWED_TABLES
    ):
        return  # other data (e.g. CI's synthetic store): nothing to compare
    for path in QUESTION_SETS:
        for o, li in zip(agent.gold_cases(path, oss), agent.gold_cases(path, lite), strict=True):
            assert _same_gold(o["expected"], li["expected"]), (path.name, o["id"])


def test_duckdb_cannot_reach_files() -> None:
    if not (DELTA / "gold_quality").is_dir():
        pytest.skip(f"no local Delta tables in {DELTA}")
    wh = profiles.build("oss", "warehouse")
    with pytest.raises(RuntimeError):
        wh.query("SELECT * FROM read_text('/etc/hostname')")
    with pytest.raises(RuntimeError):
        wh.query("SET enable_external_access = true")


def _same_gold(a: object, b: object) -> bool:
    if a is None or b is None:
        return a is b
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    except ValueError:
        return a == b


@pytest.mark.skipif(not PAID, reason="paid stack: set POESIA_TEST_PAID=1")
@pytest.mark.parametrize("path", QUESTION_SETS, ids=lambda p: p.name)
def test_gold_answers_agree_across_stacks(path: Path) -> None:
    if not (DELTA / "gold_quality").is_dir():
        pytest.skip(f"no local Delta tables in {DELTA}")
    oss = agent.gold_cases(path, profiles.build("oss", "warehouse"))
    paid = agent.gold_cases(path, profiles.build("azure_dbx", "warehouse"))
    differ = [
        (o["id"], o["expected"], p["expected"])
        for o, p in zip(oss, paid, strict=True)
        if not _same_gold(o["expected"], p["expected"])
    ]
    assert not differ, json.dumps(differ)
