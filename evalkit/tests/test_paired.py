"""The paired analysis: its t quantiles against printed tables, the sign test, the equivalence verdict."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root

from evalkit.cli import paired  # noqa: E402
from evalkit.core import rag  # noqa: E402


@pytest.mark.parametrize(
    ("p", "df", "t"),
    [(0.95, 10, 1.812461), (0.95, 119, 1.657759), (0.975, 30, 2.042272), (0.95, 1, 6.313752)],
)
def test_t_quantiles_match_the_tables(p: float, df: int, t: float) -> None:
    assert paired.t_ppf(p, df) == pytest.approx(t, abs=1e-5)


def test_sign_test_is_exact() -> None:
    assert paired.sign_test(2, 0) == 0.5  # two discordant questions show nothing
    assert paired.sign_test(9, 1) == pytest.approx(0.021484375)
    assert paired.sign_test(0, 0) == 1.0


def _runs(ids: list[str], correct: dict[str, list[bool]]) -> dict[str, list[bool]]:
    return {i: correct[i] for i in ids}


def test_identical_stacks_are_equivalent_and_a_large_gap_is_not() -> None:
    ids = [f"q{i}" for i in range(120)]
    same = {i: [n % 3 != 0] * 3 for n, i in enumerate(ids)}
    r = paired.compare(ids, same, same, 0.10)
    assert r["equivalent"] and r["mean_diff"] == 0 and r["sign_test_p"] == 1.0
    worse = {i: [False] * 3 if n < 30 else same[i] for n, i in enumerate(ids)}
    r = paired.compare(ids, worse, same, 0.10)
    assert not r["equivalent"] and r["mean_diff"] < -0.10 + 1e-9


def test_scores_refuse_a_file_with_other_questions(tmp_path: Path) -> None:
    f = tmp_path / "run.json"
    f.write_text(json.dumps({"results": [{"id": "q1", "correct": True}]}))
    with pytest.raises(SystemExit):
        paired.scores([f], ["q1", "q2"])
    assert paired.scores([f, f], ["q1"]) == {"q1": [True, True]}


class _Fake:
    def search(self, question: str, top: int) -> list[dict]:
        return [
            {"id": f"c{k}", "path": "a.md", "heading": "h", "content": f"{question} {k}", "x": 1}
            for k in range(top)
        ]

    def corpus_commit(self) -> str:
        return "34762ff"


def test_fixed_passages_replay_exactly_what_was_stored(tmp_path: Path) -> None:
    items = [{"question": "q one"}, {"question": "q two"}]
    stored = rag.stored_passages(_Fake(), "oss", items)
    f = tmp_path / "p.json"
    f.write_text(json.dumps(stored))
    fixed = rag.FixedPassages(f)
    assert fixed.search("q two", rag.TOP) == stored["passages"]["q two"]
    assert len(fixed.search("q one", rag.TOP)) == rag.TOP and "x" not in fixed.search("q one", 1)[0]
    assert fixed.corpus_commit() == "34762ff" and fixed.source == "oss"
    with pytest.raises(KeyError):
        fixed.search("not stored", rag.TOP)


def test_the_capability_matrix_lists_every_port_on_both_stacks(tmp_path: Path) -> None:
    from evalkit.cli import matrix

    lines = matrix.declared()  # reads the adapter classes only: no SDK, no service
    assert len(lines) == 2 + len(matrix.PORTS)
    assert {"oss", "lite"} <= set(matrix.STACKS) and "claude" not in matrix.STACKS
    assert all(
        line.count("`") >= 2 * len(matrix.STACKS) for line in lines[2:]
    )  # one adapter named per stack
    junit = tmp_path / "j.xml"
    junit.write_text(
        '<testsuites><testsuite><testcase name="test_a[oss]"/>'
        '<testcase name="test_a[lite]"><skipped message="paid stack: set POESIA_TEST_PAID=1"/></testcase>'
        '<testcase name="test_b[oss]"><failure/></testcase></testsuite></testsuites>'
    )
    rows = matrix.tested(junit)
    row_a = next(r for r in rows if r.startswith("| `test_a`"))
    assert "pass" in row_a and "skip (paid stack: set POESIA_TEST_PAID=1)" in row_a
    assert "FAIL" in next(r for r in rows if r.startswith("| `test_b`"))
