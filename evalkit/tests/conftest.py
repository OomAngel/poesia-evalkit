"""Shared fixtures, and the switch that makes CI fail where the open stack could not be tested.

With EVALKIT_REQUIRE_OPEN=1 (the CI job that deletes databricks/ and azure_rag/), a test of the open
stack that skips (no PySpark, no Java, no DuckDB delta extension, no Delta tables) fails instead:
silence must not pass for green. Only skips whose reason starts with "paid stack" stay skips.
"""

from __future__ import annotations

import os

import pytest

REQUIRE_OPEN = os.environ.get("EVALKIT_REQUIRE_OPEN") == "1"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if REQUIRE_OPEN and report.skipped:
        reason = str(report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longrepr)
        if not reason.startswith("Skipped: paid stack") and not reason.startswith("paid stack"):
            report.outcome = "failed"
            report.longrepr = f"EVALKIT_REQUIRE_OPEN=1 and the open stack was not tested: {reason}"


@pytest.fixture(scope="session")
def spark():
    """One local Spark session with Delta for every test that builds tables."""
    pytest.importorskip("pyspark")
    pytest.importorskip("delta")
    from evalkit.lakehouse.build_local import spark_session

    s = spark_session()
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()
