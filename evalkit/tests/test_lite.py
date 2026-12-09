"""The lite profile: shipped tables and chunks, BM25 retrieval; no server, no Java, no GPU."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # the repository root, for evalkit

from evalkit import profiles  # noqa: E402
from evalkit.core import agent, rag  # noqa: E402

SET_1204 = REPO / "evalkit" / "questions" / "rag" / "questions_heldout_2026-12-04.json"


CHUNKS = REPO / "evalkit" / "data" / "lite" / "docs_chunks.jsonl"
needs_chunks = pytest.mark.skipif(
    not CHUNKS.is_file(),
    reason="no doc chunks: python -m evalkit.cli.rag --stack lite index --repo <poesia clone> --commit a718a95",
)


@needs_chunks
def test_the_shipped_chunks_are_the_public_docs_at_one_commit() -> None:
    r = profiles.build("lite", "retriever")
    rows = r.chunks()
    assert len(rows) == 1250 and len({x["path"] for x in rows}) == 51
    assert r.corpus_commit().startswith("a718a95")
    hits = r.search("Which license does the engine use?", rag.TOP)
    assert len(hits) == rag.TOP and set(hits[0]) == {"id", "path", "heading", "content"}


@needs_chunks
@pytest.mark.skipif(
    not SET_1204.is_file(), reason="the held-out sets stay in the private repository"
)
def test_bm25_alone_reproduces_the_recorded_retrieval() -> None:
    """INFRASTRUCTURE_DECISIONS section 12: BM25 alone, 18 of 25 answer files, MRR 0.667 on set 2026-12-04."""
    out = rag.retrieval_scores(
        profiles.build("lite", "retriever"), json.loads(SET_1204.read_text())
    )
    assert (out["hit_at_5"], out["mrr_at_5"]) == (18, 0.667)


class _Scripted:
    """A chat model that asks for one query, then answers with the value it got back."""

    model = "scripted"

    def chat(self, messages, tools=None, temperature=0):
        from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageFunctionToolCall
        from openai.types.chat.chat_completion_message_function_tool_call import Function

        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2)
        tool = [m for m in messages if m["role"] == "tool"]
        if not tool:
            sql = "SELECT count(DISTINCT run_id) FROM gold_eval_by_language"
            call = ChatCompletionMessageFunctionToolCall(
                id="c1",
                type="function",
                function=Function(name="run_sql", arguments=json.dumps({"sql": sql})),
            )
            return ChatCompletionMessage(role="assistant", content=None, tool_calls=[call]), usage
        value = int(json.loads(tool[-1]["content"])["rows"][0][0])
        return ChatCompletionMessage(
            role="assistant", content=json.dumps({"answer": "runs", "value": value})
        ), usage


def test_the_agent_answers_from_the_shipped_tables() -> None:
    wh = profiles.build("lite", "warehouse")
    a = agent.ask("How many evaluation runs are recorded?", wh, _Scripted(), agent.describe(wh))
    assert a.value == 73 and len(a.queries) == 1 and not a.refused
