"""The only door the evaluation agent has to data: one read-only query over allowlisted tables.

The model proposes SQL; this module decides. A query passes only if it is a single SELECT (or
WITH ... SELECT) statement, names only the allowlisted tables, contains no write or admin keyword,
and gets a row limit. Everything else is refused with the reason, which goes back to the model.
"""

from __future__ import annotations

import re

ALLOWED_TABLES = frozenset(
    {"gold_eval_by_language", "gold_training_curves", "gold_quality", "silver_runs"}
)
MAX_ROWS = 50

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|merge|drop|create|alter|truncate|grant|revoke|copy|put|"
    r"optimize|vacuum|restore|refresh|call|use|set|reset|msck|analyze|cache|uncache|"
    r"load|export|import|describe|show|read_files|system|attach|detach|install|pragma|checkpoint)\b",
    re.IGNORECASE,
)
_TABLE_REF = re.compile(r"\b(?:from|join)\s+([`\w.]+)", re.IGNORECASE)
_CTE_NAME = re.compile(r"(?:\bwith|,)\s*([A-Za-z_]\w*)\s+as\s*\(", re.IGNORECASE)
_LIMIT = re.compile(r"\blimit\s+(\d+)\s*$", re.IGNORECASE)


class Refused(ValueError):
    """The query was refused; the message says why."""


def check(sql: str) -> str:
    """Return the query to run (with a row limit), or raise ``Refused``."""
    q = sql.strip().rstrip(";").strip()
    if not q:
        raise Refused("empty query")
    if ";" in q:
        raise Refused("one statement only")
    if "--" in q or "/*" in q:
        raise Refused("no comments in the query")
    if not re.match(r"^(select|with)\b", q, re.IGNORECASE):
        raise Refused("only SELECT queries")
    bad = _FORBIDDEN.search(q)
    if bad:
        raise Refused(f"keyword not allowed: {bad.group(1).lower()}")
    ctes = {m.group(1).lower() for m in _CTE_NAME.finditer(q)}
    refs = [m.group(1).strip("`").lower() for m in _TABLE_REF.finditer(q)]
    if not refs:
        raise Refused("the query reads no table")
    for ref in refs:
        if "." in ref:
            raise Refused(f"name tables without a schema: {ref}")
        if ref not in ALLOWED_TABLES and ref not in ctes:
            raise Refused(f"table not allowed: {ref}; allowed: {', '.join(sorted(ALLOWED_TABLES))}")
    m = _LIMIT.search(q)
    if m:
        if int(m.group(1)) > MAX_ROWS:
            q = q[: m.start()] + f"LIMIT {MAX_ROWS}"
    else:
        q = f"{q} LIMIT {MAX_ROWS}"
    return q
