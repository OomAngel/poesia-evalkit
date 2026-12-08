"""The ports: what the core needs from the outside, named after the need, not after a product.

A Reranker port waits for a reranker on either stack (none is used yet).
"""

from __future__ import annotations

from typing import Any, Protocol

from evalkit.capabilities import Capabilities


class Warehouse(Protocol):
    """Read-only SQL over the evaluation tables, addressed by bare table names.

    ``query`` returns column names and rows; every value is a string or None, whatever the engine's
    types, so the model and the scorer see the same thing on every stack. It raises RuntimeError when the
    engine refuses the statement. ``columns`` returns (name, type) pairs of one table in table order.
    """

    capabilities: Capabilities

    def query(self, sql: str) -> tuple[list[str], list[list[Any]]]: ...

    def columns(self, table: str) -> list[tuple[str, str]]: ...


class ChatModel(Protocol):
    """A chat model behind the OpenAI chat-completions wire protocol, with function tools.

    ``chat`` returns the assistant message (an OpenAI message object, with ``content`` and
    ``tool_calls``) and the token usage (with ``prompt_tokens`` and ``completion_tokens``, or None).
    """

    capabilities: Capabilities
    model: str

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0
    ) -> tuple[Any, Any]: ...


class Retriever(Protocol):
    """Hybrid search over the chunked docs.

    ``index`` replaces the index with ``docs`` (each with id, path, heading, chunk, commit, content) and
    returns a manifest; ``search`` returns the top passages, each with id, path, heading and content;
    ``corpus_commit`` is the commit the index was built from, or None when it is empty.
    """

    capabilities: Capabilities

    def index(self, docs: list[dict]) -> dict: ...

    def search(self, question: str, top: int) -> list[dict]: ...

    def corpus_commit(self) -> str | None: ...


class Tracker(Protocol):
    """Where evaluations are recorded: an MLflow tracking server. ``activate`` points the MLflow client
    at it and selects (or creates) the experiment ``name``; it returns the experiment's full name."""

    capabilities: Capabilities

    def activate(self, name: str) -> str: ...


class Telemetry(Protocol):
    """Where a service's traces go. ``configure`` installs the exporter and instruments the FastAPI
    ``app`` of ``service``; it is called once, after the app is created and before it starts. Spans are written with the OpenTelemetry
    API, so the code that sets span attributes is the same on every stack."""

    capabilities: Capabilities

    def configure(self, service: str, app: Any = None) -> None: ...
