"""The capability matrix: what each profile's adapters declare, and which conformance tests pass on each stack.

    python -m pytest evalkit/tests/test_warehouse_conformance.py --junitxml evalkit/out/conformance.xml  # POESIA_TEST_PAID=1 for both
    python -m evalkit.cli.matrix --junit evalkit/out/conformance.xml > evalkit/out/capability_matrix.md

Declared capabilities come from the adapter classes (no adapter is built, no service is called). Test results come
from a JUnit file: a test parametrized by stack (``test_x[oss]``) is one row, with pass, fail or skip per stack; a
skip is shown with its reason, so a gap is visible rather than silent.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root, for evalkit

from evalkit import profiles  # noqa: E402

PORTS = ("warehouse", "chat", "retriever", "tracker", "telemetry")
# every profile that fills all five ports (a one-port profile such as claude.toml is used through POESIA_<PORT>_STACK)
STACKS = tuple(
    p.stem
    for p in sorted(profiles.PROFILES.glob("*.toml"))
    if set(PORTS) <= set(profiles.read(p.stem))
)


def declared() -> list[str]:
    lines = ["| port | " + " | ".join(STACKS) + " |", "|---|" + "---|" * len(STACKS)]
    for port in PORTS:
        cells = []
        for stack in STACKS:
            module, _, attr = profiles.read(stack)[port]["factory"].partition(":")
            cls = getattr(importlib.import_module(module), attr)
            caps = getattr(cls, "capabilities", None)
            if caps is None:  # set per instance (FixedPassages); not a profile adapter
                cells.append(f"`{attr}`")
                continue
            extra = f"; {caps.dialect}" if caps.dialect else ""
            cells.append(f"`{attr}`: {', '.join(sorted(caps.features)) or '-'}{extra}")
        lines.append(f"| {port} | " + " | ".join(cells) + " |")
    return lines


def tested(junit: Path) -> list[str]:
    rows: dict[str, dict[str, str]] = {}
    # the JUnit file our own pytest run wrote, not outside input
    for case in ET.parse(junit).getroot().iter("testcase"):  # noqa: S314
        name = case.get("name", "")
        test, _, param = name.partition("[")
        stack = param.rstrip("]") if param.rstrip("]") in STACKS else None
        if stack is None:
            continue
        if case.find("failure") is not None or case.find("error") is not None:
            status = "FAIL"
        elif (skip := case.find("skipped")) is not None:
            status = f"skip ({(skip.get('message') or '').removeprefix('Skipped: ')})"
        else:
            status = "pass"
        rows.setdefault(test, {})[stack] = status
    lines = ["| conformance test | " + " | ".join(STACKS) + " |", "|---|" + "---|" * len(STACKS)]
    for test, by in sorted(rows.items()):
        lines.append(f"| `{test}` | " + " | ".join(by.get(s, "-") for s in STACKS) + " |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--junit", type=Path, help="a JUnit XML file of the conformance tests")
    a = ap.parse_args()
    out = ["## Declared by each profile's adapters", "", *declared()]
    if a.junit:
        out += ["", f"## Conformance tests ({a.junit.name})", "", *tested(a.junit)]
    print("\n".join(out))


if __name__ == "__main__":
    main()
