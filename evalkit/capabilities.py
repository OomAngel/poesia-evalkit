"""What an adapter can do, declared rather than hidden behind the lowest common denominator."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Capabilities:
    """``stack`` names the stack ("oss" or "azure_dbx"); ``dialect`` is what the model is told it writes
    (it is part of the prompt, so it must stay stable); ``features`` lists what only some adapters have,
    for example "managed_identity" or "query_history"."""

    stack: str
    dialect: str = ""
    features: frozenset[str] = field(default_factory=frozenset)

    def has(self, feature: str) -> bool:
        return feature in self.features
