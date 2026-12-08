"""Load a profile: which adapter fills each port.

A profile is ``evalkit/profiles/<name>.toml`` with one table per port::

    [warehouse]
    factory = "evalkit.adapters.oss.duckdb_warehouse:DuckDBWarehouse"
    delta_dir = "${POESIA_DELTA_DIR:-evalkit/out/delta}"

``factory`` is ``module:attribute``; the other keys are its keyword arguments. ``${VAR}`` and
``${VAR:-default}`` take values from the environment, so profiles hold no resource names or secrets.
Adapters are imported only when their profile is loaded: the core never imports one.
"""

from __future__ import annotations

import importlib
import os
import re
import tomllib
from pathlib import Path
from typing import Any

PROFILES = Path(__file__).resolve().parent / "profiles"
_VAR = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    if not isinstance(value, str):
        return value

    def sub(m: re.Match) -> str:
        name, default = m.group(1), m.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise KeyError(f"profile needs the environment variable {name}")

    return _VAR.sub(sub, value)


def read(name: str) -> dict[str, dict[str, Any]]:
    path = PROFILES / f"{name}.toml"
    if not path.is_file():
        known = sorted(p.stem for p in PROFILES.glob("*.toml"))
        raise SystemExit(f"no profile {name!r}; known: {', '.join(known)}")
    with path.open("rb") as f:
        return tomllib.load(f)


def build(name: str, port: str) -> Any:
    """The adapter instance that fills ``port`` in profile ``name``.

    $POESIA_<PORT>_STACK takes that one port from another profile, for example POESIA_TRACKER_STACK=oss
    records an Azure + Databricks run in the self-hosted MLflow.
    """
    name = os.environ.get(f"POESIA_{port.upper()}_STACK", name)
    spec = dict(read(name)[port])
    module, _, attr = spec.pop("factory").partition(":")
    factory = getattr(importlib.import_module(module), attr)
    return factory(**{k: _expand(v) for k, v in spec.items()})


def default() -> str:
    """The profile to use when none is given: $POESIA_STACK, else the open-source one."""
    return os.environ.get("POESIA_STACK", "oss")
