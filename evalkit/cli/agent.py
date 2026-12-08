"""Ask questions about PoesIA's model evaluations, on either stack.

The agent itself lives in ``evalkit.core.agent``; this is its command line. A profile picks the
warehouse and the chat model (``evalkit/profiles/<name>.toml``):

    python -m evalkit.cli.agent --stack azure_dbx "Which language has the highest mean metre pass rate?"
    python -m evalkit.cli.agent --stack oss --eval evalkit/questions/agent/questions.json
    python -m evalkit.cli.agent --stack azure_dbx --gold evalkit/questions/agent/questions.json
    python -m evalkit.cli.track evalkit/questions/agent/questions.json   (the same, recorded in MLflow)

``--stack`` defaults to $POESIA_STACK, else "oss". ``--gold`` prints each question's gold answer from
the warehouse alone (no model), to compare stacks. Configuration of each stack: its profile file.
azure_dbx needs AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_DEPLOYMENT and an Azure sign-in (``az login``);
no API key exists or is stored. oss needs POESIA_LLM_MODEL and a local OpenAI-compatible server.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root, for evalkit

from evalkit import profiles  # noqa: E402
from evalkit.core import agent  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--stack", default=profiles.default(), help="profile name (oss, azure_dbx)")
    ap.add_argument("--eval", type=Path, help="a questions file with gold SQL")
    ap.add_argument(
        "--gold", type=Path, help="print the gold answers of a questions file, no model"
    )
    a = ap.parse_args()
    wh = profiles.build(a.stack, "warehouse")
    if a.gold:
        print(json.dumps(agent.gold_cases(a.gold, wh), indent=2, default=str))
        return
    if not (a.eval or a.question):
        ap.error("give a question, --eval or --gold")
    chat = profiles.build(a.stack, "chat")
    tables = agent.describe(wh)
    if a.eval:
        print(json.dumps(agent.evaluate(a.eval, wh, chat, tables), indent=2, default=str))
    else:
        out = agent.ask(a.question, wh, chat, tables)
        print(json.dumps(out.__dict__, indent=2, default=str))


if __name__ == "__main__":
    main()
