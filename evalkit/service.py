"""The evaluation agent as a small web service (Azure Container Apps, or Compose on the Veriton).

    POST /ask      {"question": "..."}  -> the agent's answer, the queries that ran, tokens, seconds
    GET  /healthz  -> {"status": "ok"} without touching Azure OpenAI or Databricks

Sign-in is handled in front of the app by Container Apps authentication (Entra ID); the app itself
trusts nothing from the caller but the question. Azure OpenAI is reached with the app's managed
identity, Databricks with a token the platform injects from Key Vault. The stack comes from
$POESIA_STACK (default azure_dbx); each port can come from the other stack with POESIA_<PORT>_STACK.
Telemetry is the profile's [telemetry] port: Application Insights on azure_dbx (when
APPLICATIONINSIGHTS_CONNECTION_STRING is set), the Veriton's OpenTelemetry collector on oss. Every
request carries the answer's tokens, query count, refusals and latency as span attributes, written
with the OpenTelemetry API on both (never the question text).
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Run as ``uvicorn evalkit.service:app`` from the folder that holds evalkit/ (the image's /app, or the
# repository root); the path line also lets ``python evalkit/service.py``-style imports find the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from evalkit import profiles  # noqa: E402
from evalkit.core import agent  # noqa: E402

MAX_QUESTION_CHARS = 500
_state: dict = {}


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)


STACK = os.environ.get("POESIA_STACK", "azure_dbx")


@asynccontextmanager
async def lifespan(app: FastAPI):
    wh = profiles.build(STACK, "warehouse")
    _state.update(wh=wh, chat=profiles.build(STACK, "chat"), tables=agent.describe(wh))
    yield


app = FastAPI(title="PoesIA evaluation agent", lifespan=lifespan)
# After the app exists and before it starts: the exporter instruments this app.
profiles.build(STACK, "telemetry").configure("poesia-eval-agent", app)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Question) -> dict:
    try:
        a = agent.ask(q.question, _state["wh"], _state["chat"], _state["tables"])
    except Exception as err:  # the model or warehouse failed: report it, keep serving
        raise HTTPException(
            status_code=502, detail=f"upstream failure: {type(err).__name__}"
        ) from err
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        span.set_attribute("agent.tokens", a.prompt_tokens + a.completion_tokens)
        span.set_attribute("agent.queries", len(a.queries))
        span.set_attribute("agent.refused", len(a.refused))
        span.set_attribute("agent.seconds", a.seconds)
    except ImportError:
        pass
    return {
        "answer": a.answer,
        "value": a.value,
        "queries": a.queries,
        "refused": a.refused,
        "tokens": a.prompt_tokens + a.completion_tokens,
        "seconds": a.seconds,
    }
