"""Tracker port on a self-hosted MLflow server (the Veriton, through the SSH tunnel by default)."""

from __future__ import annotations

from evalkit.capabilities import Capabilities


class MlflowServerTracker:
    capabilities = Capabilities(stack="oss", features=frozenset({"self_hosted"}))

    def __init__(self, uri: str) -> None:
        self.uri = uri

    def activate(self, name: str) -> str:
        import mlflow

        mlflow.set_tracking_uri(self.uri)
        mlflow.set_experiment(name)
        return name
