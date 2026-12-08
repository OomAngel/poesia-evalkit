"""Paired comparison of two stacks on one question set: per-question table, equivalence test, sign test.

    python -m evalkit.cli.paired evalkit/questions/rag/<set>.json --margin 0.10 \\
        --a oss evalkit/out/rag/<set>_oss_e2e_<run>.json ... --b azure_dbx evalkit/out/rag/<set>_azure_dbx_e2e_<run>.json ...

Each result file is one run of ``evalkit.cli.rag eval`` (its "results" rows, one per question, with
"correct"). A question's score on a stack is the mean of its "correct" over that stack's K runs, so it is
0, 1/K, ..., 1. The paired difference is a - b per question. Equivalence (TOST, alpha 0.05): the 90%
confidence interval of the mean difference (Student t, n - 1 degrees of freedom) lies inside
(-margin, +margin). The sign test counts the questions whose majority verdicts differ (exact, two-sided).
Every file must hold exactly the set's question ids; the analysis refuses otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root, for evalkit


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularized incomplete beta function (Lentz's method)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _ibeta(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * _ibeta(df / 2, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_ppf(p: float, df: float) -> float:
    """Quantile of Student's t by bisection on the CDF."""
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sign_test(wins_a: int, wins_b: int) -> float:
    """Exact two-sided binomial test of wins_a against wins_b at p = 0.5."""
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def scores(files: list[Path], ids: list[str]) -> dict[str, list[bool]]:
    per: dict[str, list[bool]] = {i: [] for i in ids}
    for f in files:
        rows = json.loads(f.read_text(encoding="utf-8"))["results"]
        got = [r["id"] for r in rows]
        if sorted(got) != sorted(ids) or len(got) != len(set(got)):
            raise SystemExit(f"{f}: its question ids are not exactly the set's")
        for r in rows:
            per[r["id"]].append(bool(r["correct"]))
    return per


def compare(
    ids: list[str], a: dict[str, list[bool]], b: dict[str, list[bool]], margin: float
) -> dict:
    rows = []
    for i in ids:
        sa, sb = statistics.mean(a[i]), statistics.mean(b[i])
        rows.append({"id": i, "a": a[i], "b": b[i], "score_a": sa, "score_b": sb, "diff": sa - sb})
    n = len(rows)
    diffs = [r["diff"] for r in rows]
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    t90 = t_ppf(0.95, n - 1)
    lo, hi = mean - t90 * se, mean + t90 * se
    if se > 0:
        p_lower = 1.0 - t_cdf((mean + margin) / se, n - 1)  # H0: diff <= -margin
        p_upper = t_cdf((mean - margin) / se, n - 1)  # H0: diff >= +margin
    else:
        p_lower = p_upper = 0.0 if abs(mean) < margin else 1.0
    maj_a = {r["id"]: r["score_a"] > 0.5 for r in rows}
    maj_b = {r["id"]: r["score_b"] > 0.5 for r in rows}
    wins_a = sum(maj_a[i] and not maj_b[i] for i in ids)
    wins_b = sum(maj_b[i] and not maj_a[i] for i in ids)
    return {
        "questions": n,
        "runs_a": len(next(iter(a.values()))) if a else 0,
        "runs_b": len(next(iter(b.values()))) if b else 0,
        "mean_a": round(statistics.mean(r["score_a"] for r in rows), 4),
        "mean_b": round(statistics.mean(r["score_b"] for r in rows), 4),
        "mean_diff": round(mean, 4),
        "ci90": [round(lo, 4), round(hi, 4)],
        "margin": margin,
        "tost_p": round(max(p_lower, p_upper), 4),
        "equivalent": lo > -margin and hi < margin,
        "majority_wins_a": wins_a,
        "majority_wins_b": wins_b,
        "sign_test_p": round(sign_test(wins_a, wins_b), 4),
        "results": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("questions", type=Path)
    ap.add_argument("--margin", type=float, required=True)
    ap.add_argument("--a", nargs="+", required=True, help="label, then the result files of stack a")
    ap.add_argument("--b", nargs="+", required=True, help="label, then the result files of stack b")
    ap.add_argument(
        "--out", type=Path, help="write the full comparison (with the per-question table) here"
    )
    x = ap.parse_args()
    ids = [q["id"] for q in json.loads(x.questions.read_text(encoding="utf-8"))]
    a = scores([Path(f) for f in x.a[1:]], ids)
    b = scores([Path(f) for f in x.b[1:]], ids)
    result = {"a": x.a[0], "b": x.b[0], "questions_file": x.questions.name} | compare(
        ids, a, b, x.margin
    )
    if x.out:
        x.out.parent.mkdir(parents=True, exist_ok=True)
        x.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
