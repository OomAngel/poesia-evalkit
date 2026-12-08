"""The agent's note to the model when a query matched nothing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root

from evalkit.core.agent import matched_nothing  # noqa: E402


@pytest.mark.parametrize("rows", [[], [["0"]], [[None]], [["0", None]], [["0.0"]]])
def test_no_rows_or_a_lone_zero_count_matched_nothing(rows: list[list]) -> None:
    assert matched_nothing(rows)


@pytest.mark.parametrize("rows", [[["7"]], [["0"], ["0"]], [["es", "0"]], [["0.87"]]])
def test_a_real_result_is_left_alone(rows: list[list]) -> None:
    assert not matched_nothing(rows)
