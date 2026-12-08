"""Tracker and Telemetry ports for the lite profile: nothing to run beside the program.

``LocalTracker`` records evaluations in an MLflow store in one SQLite file (needs the ``mlflow`` package, only for the
evaluation commands; asking a question does not track). ``NoTelemetry`` sends nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evalkit.capabilities import Capabilities

REPO = Path(__file__).resolve().parents[3]


class LocalTracker:
    capabilities = Capabilities(stack="lite", features=frozenset({"local_file"}))

    def __init__(self, path: str) -> None:
        p = Path(path).expanduser()
        self.path = p if p.is_absolute() else REPO / p

    def activate(self, name: str) -> str:
        try:
            import mlflow
        except ImportError as err:
            raise SystemExit("evaluations need MLflow: pip install mlflow") from err
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{self.path}")
        mlflow.set_experiment(name)
        return name


class NoTelemetry:
    capabilities = Capabilities(stack="lite", features=frozenset())

    def __init__(self) -> None:
        pass

    def configure(self, service: str, app: Any = None) -> None:
        return None
