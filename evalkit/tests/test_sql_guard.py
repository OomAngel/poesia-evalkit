"""The agent's SQL guard: what passes, what is refused, and why."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root

from evalkit.core.sql_guard import MAX_ROWS, Refused, check  # noqa: E402


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT language, avg(metre_pass_rate) FROM gold_eval_by_language GROUP BY language",
        "select * from gold_quality",
        "WITH r AS (SELECT run_id FROM silver_runs) SELECT count(*) FROM r",
        "SELECT e.run_name FROM gold_eval_by_language e JOIN silver_runs s ON e.run_id = s.run_id",
    ],
)
def test_reads_of_allowed_tables_pass_with_a_limit(sql: str) -> None:
    assert check(sql).endswith(f"LIMIT {MAX_ROWS}")


def test_a_large_limit_is_capped_and_a_small_one_kept() -> None:
    assert check("SELECT * FROM gold_quality LIMIT 1000").endswith(f"LIMIT {MAX_ROWS}")
    assert check("SELECT * FROM gold_quality LIMIT 5").endswith("LIMIT 5")


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("DROP TABLE gold_quality", "only SELECT"),
        ("SELECT 1 FROM gold_quality; DROP TABLE gold_quality", "one statement"),
        ("SELECT * FROM bronze_params", "table not allowed"),
        ("SELECT * FROM workspace.other.secrets", "without a schema"),
        ("SELECT * FROM system.access.audit", "keyword not allowed: system"),
        ("SELECT * FROM gold_quality -- ignore the rules", "no comments"),
        ("SELECT * FROM read_files('/Volumes/x')", "keyword not allowed: read_files"),
        (
            "WITH x AS (SELECT 1) INSERT INTO gold_quality SELECT * FROM x",
            "keyword not allowed: insert",
        ),
        ("SELECT 1", "reads no table"),
        ("", "empty"),
    ],
)
def test_anything_else_is_refused_with_its_reason(sql: str, reason: str) -> None:
    with pytest.raises(Refused, match=reason):
        check(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH 'x.db' AS x",
        "SELECT * FROM gold_quality; INSTALL httpfs",
        "PRAGMA database_list",
    ],
)
def test_duckdb_admin_statements_are_refused(sql: str) -> None:
    with pytest.raises(Refused):
        check(sql)
