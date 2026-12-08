"""ChatModel port on a local OpenAI-compatible server (Ollama, vLLM, llama.cpp server).

The same client and wire protocol as the paid side; only the address and the model differ. Tool calls
need a model and server that support them (vLLM loads a parser per model; Ollama has no tool_choice).
"""

from __future__ import annotations

from typing import Any

from evalkit.capabilities import Capabilities


class OpenAICompatChat:
    capabilities = Capabilities(stack="oss", features=frozenset({"local"}))

    def __init__(self, base_url: str, model: str, api_key: str = "local") -> None:
        from openai import OpenAI

        self.model = model
        # a local server needs no key; the client wants one, so an empty key becomes a placeholder
        self.client = OpenAI(base_url=base_url, api_key=api_key or "local")

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0
    ) -> tuple[Any, Any]:
        extra = {"tools": tools} if tools else {}
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature, **extra
        )
        return r.choices[0].message, r.usage
