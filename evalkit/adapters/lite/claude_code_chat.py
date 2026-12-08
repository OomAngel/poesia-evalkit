"""ChatModel port on the user's own Claude subscription, through their local Claude Code CLI.

The second model route of the lite profile: nothing to install beyond Claude Code, signed in; usage counts against
the user's subscription. Each call runs ``claude -p`` once with tools, MCP servers and settings off and our own system
prompt, the conversation as one transcript, and a JSON schema for the reply: either one tool call
``{"name", "arguments"}`` or ``null`` with the final text. The reply is returned as an OpenAI chat message, so
``evalkit.core.agent`` and ``evalkit.core.rag`` run unchanged.

Limits: no temperature control (the CLI has none); one tool call per turn; the transcript is sent again every turn.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from evalkit.capabilities import Capabilities

# Every Anthropic or Claude Code variable is removed from the CLI's environment: an API key or a cloud switch would
# bill an account other than the user's subscription, and a parent Claude Code session's own variables (its session
# id, messaging socket and token) must not reach a child run. Kept: the folder of the user's sign-in.
_KEEP = frozenset({"CLAUDE_CONFIG_DIR"})


def _clean_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if k in _KEEP or not k.startswith(("ANTHROPIC", "CLAUDE"))
    }


def _schema(tool_names: list[str]) -> dict:
    tool = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": tool_names},
            "arguments": {"type": "object"},
        },
        "required": ["name", "arguments"],
    }
    return {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "tool": {"anyOf": [{"type": "null"}, tool] if tool_names else [{"type": "null"}]},
        },
        "required": ["text", "tool"],
    }


def _transcript(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        if role == "user":
            lines.append(f"USER:\n{m.get('content') or ''}")
        elif role == "assistant":
            for call in m.get("tool_calls") or []:
                fn = call["function"]
                lines.append(f"YOU CALLED {fn['name']} (id {call['id']}) WITH {fn['arguments']}")
            if m.get("content"):
                lines.append(f"YOU SAID:\n{m['content']}")
        elif role == "tool":
            lines.append(f"TOOL RESULT (id {m.get('tool_call_id')}):\n{m.get('content') or ''}")
    return "\n\n".join(lines)


class ClaudeCodeChat:
    capabilities = Capabilities(
        stack="lite", features=frozenset({"subscription", "structured_output"})
    )

    def __init__(self, model: str = "sonnet", cli: str = "claude", timeout_s: str = "300") -> None:
        self.model, self.cli, self.timeout = model, cli, int(timeout_s)
        self._calls = 0

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0
    ) -> tuple[Any, Any]:
        from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageFunctionToolCall
        from openai.types.chat.chat_completion_message_function_tool_call import Function

        tools = tools or []
        names = [t["function"]["name"] for t in tools]
        system = "\n\n".join(
            m["content"] for m in messages if m.get("role") == "system" and m.get("content")
        )
        if tools:
            system += "\n\nTools you may call, one per reply (put it in `tool`; set `tool` to null when you answer):\n"
            system += "\n".join(json.dumps(t["function"], ensure_ascii=False) for t in tools)
        system += "\n\nReply only in the given JSON shape: `text` is your message (empty while you call a tool)."
        env = _clean_env()
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "system.txt"
            sp.write_text(system, encoding="utf-8")
            os.chmod(sp, 0o600)
            cmd = [
                self.cli, "-p", "--output-format", "json", "--json-schema", json.dumps(_schema(names)),
                "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
                "--system-prompt-file", str(sp), "--model", self.model,
            ]  # fmt: skip
            r = subprocess.run(  # noqa: S603 (fixed argument list; the user's own CLI)
                cmd, input=_transcript(messages), capture_output=True, text=True, env=env, cwd=tmp,
                timeout=self.timeout, check=False,
            )  # fmt: skip
        try:
            out = json.loads(r.stdout)
        except json.JSONDecodeError as err:
            raise RuntimeError(
                f"claude -p failed ({r.returncode}): {r.stderr.strip()[:300]}"
            ) from err
        if out.get("is_error"):
            raise RuntimeError(f"claude -p error: {str(out.get('result'))[:300]}")
        reply = out.get("structured_output") or {}
        u = out.get("usage") or {}
        usage = SimpleNamespace(
            prompt_tokens=u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0),
            completion_tokens=u.get("output_tokens", 0),
        )  # fmt: skip
        tool = reply.get("tool")
        if tool and tool.get("name") in names:
            self._calls += 1
            call = ChatCompletionMessageFunctionToolCall(
                id=f"call_{self._calls}", type="function",
                function=Function(name=tool["name"], arguments=json.dumps(tool.get("arguments") or {})),
            )  # fmt: skip
            msg = ChatCompletionMessage(
                role="assistant", content=reply.get("text") or None, tool_calls=[call]
            )
        else:
            msg = ChatCompletionMessage(role="assistant", content=reply.get("text") or "")
        return msg, usage
