"""The open stack end to end, with no account, no cloud and no model weights.

A synthetic MLflow store goes through the export, the Spark table build and DuckDB; a scripted
OpenAI-compatible server stands in for Ollama or vLLM (one tool call, then an answer built from the
rows the tool returned), and a stand-in OTLP collector receives the service's spans. What this proves:
the open adapters, the agent loop and the service work together without databricks/ or azure_rag/.
What it does not prove: that a real local model answers well (that is the held-out evaluation).
"""

from __future__ import annotations

import importlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root, for evalkit

from evalkit import profiles  # noqa: E402
from evalkit.core import agent  # noqa: E402
from evalkit.core.sql_guard import MAX_ROWS  # noqa: E402
from evalkit.lakehouse import export_mlflow  # noqa: E402
from evalkit.tests.synthetic_store import store  # noqa: E402

SQL = "SELECT metre_pass_rate FROM gold_eval_by_language WHERE language = 'es'"


@pytest.fixture(scope="module")
def delta_dir(spark, tmp_path_factory) -> Path:
    pytest.importorskip("duckdb")
    from evalkit.lakehouse.build_local import build

    root = tmp_path_factory.mktemp("open_stack")
    export = export_mlflow.export(store(root), root / "exports")
    counts = build(spark, export, root / "delta")
    assert counts["gold_eval_by_language"] == 1
    return root / "delta"


class _Server:
    """A local HTTP server on a free port, recording each request body."""

    def __init__(self, respond) -> None:
        self.bodies: list[bytes] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.bodies.append(body)
                status, ctype, payload = respond(self.path, body, len(outer.bodies))
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()


def _completion(message: dict) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "scripted",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }


def _scripted_model(path: str, body: bytes, n: int) -> tuple[int, str, bytes]:
    """First call: ask for SQL. Second call: answer with the value from the tool's rows."""
    assert path.endswith("/chat/completions"), path
    req = json.loads(body)
    if n % 2 == 1:
        assert req["tools"][0]["function"]["name"] == "run_sql"
        msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run_sql", "arguments": json.dumps({"sql": SQL})},
                }
            ],
        }
    else:
        tool = next(m for m in req["messages"] if m["role"] == "tool")
        value = json.loads(tool["content"])["rows"][0][0]
        text = json.dumps({"answer": f"Spanish metre pass rate {value}.", "value": float(value)})
        msg = {"role": "assistant", "content": text}
    return 200, "application/json", json.dumps(_completion(msg)).encode()


@pytest.fixture
def model_server():
    s = _Server(_scripted_model)
    yield s
    s.close()


def test_duckdb_reads_the_tables_spark_built(delta_dir: Path) -> None:
    from evalkit.adapters.oss.duckdb_warehouse import DuckDBWarehouse

    cols, rows = DuckDBWarehouse(str(delta_dir)).query(
        "SELECT language, metre_pass_rate, poems FROM gold_eval_by_language"
    )
    assert cols == ["language", "metre_pass_rate", "poems"]
    assert rows == [["es", "0.75", "18"]]  # the last logged step, as strings like Databricks gives


def test_the_agent_answers_through_a_tool_call(delta_dir, model_server, monkeypatch) -> None:
    monkeypatch.setenv("POESIA_DELTA_DIR", str(delta_dir))
    monkeypatch.setenv("POESIA_LLM_URL", f"{model_server.url}/v1")
    monkeypatch.setenv("POESIA_LLM_MODEL", "scripted")
    wh = profiles.build("oss", "warehouse")
    a = agent.ask(
        "What is the Spanish metre pass rate?",
        wh,
        profiles.build("oss", "chat"),
        agent.describe(wh),
    )
    assert a.value == 0.75
    assert a.queries == [{"sql": f"{SQL} LIMIT {MAX_ROWS}", "rows": 1}]  # the guard caps the rows
    assert not a.refused
    assert (a.prompt_tokens, a.completion_tokens) == (200, 20)
    first = json.loads(model_server.bodies[0])
    assert "gold_eval_by_language(" in first["messages"][0]["content"]  # the schema context


def test_the_service_answers_and_exports_agent_spans(delta_dir, model_server, monkeypatch) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    from fastapi.testclient import TestClient
    from opentelemetry import trace

    collector = _Server(lambda path, body, n: (200, "application/x-protobuf", b""))
    try:
        for k, v in {
            "POESIA_STACK": "oss",
            "POESIA_DELTA_DIR": str(delta_dir),
            "POESIA_LLM_URL": f"{model_server.url}/v1",
            "POESIA_LLM_MODEL": "scripted",
            "POESIA_OTLP_ENDPOINT": collector.url,
        }.items():
            monkeypatch.setenv(k, v)
        sys.modules.pop("evalkit.service", None)
        service = importlib.import_module("evalkit.service")
        with TestClient(service.app) as client:
            assert client.get("/healthz").json() == {"status": "ok"}
            r = client.post("/ask", json={"question": "What is the Spanish metre pass rate?"})
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["value"] == 0.75 and body["tokens"] == 220 and len(body["queries"]) == 1
            assert client.post("/ask", json={"question": "x"}).status_code == 422  # too short
        trace.get_tracer_provider().force_flush()
        sent = b"".join(collector.bodies)
        for attr in (b"agent.tokens", b"agent.queries", b"agent.refused", b"agent.seconds"):
            assert attr in sent, attr
        assert b"What is the Spanish" not in sent  # never the question text
    finally:
        collector.close()
