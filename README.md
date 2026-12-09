# evalkit lite

Two small question-answering programs over a real project's records, which run on an ordinary laptop with one model
you choose:

- **The evaluation agent** answers questions about the evaluations of a poetry-generation project (PoesIA): it writes
  SQL, runs it read-only over four tables, and answers with the queries it ran.
- **The docs RAG** answers questions about the PoesIA engine from its public documentation, citing the passages.

No server, no Java, no GPU, no account with us. The data and the search index come with the package; you bring the
model.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r evalkit/requirements-lite.txt     # DuckDB and the OpenAI client, about 100 MB
```

## Choose a model (one of these)

1. **A free Groq key** (fast on any machine; sign up at groq.com, create a key):
   `export POESIA_LLM_KEY=<your key>` (the default endpoint and model are Groq's `qwen/qwen3.8-27b`).
2. **An OpenRouter key** (one account, many models, your own credits; free models end in `:free`):
   `export POESIA_LLM_URL=https://openrouter.ai/api/v1 POESIA_LLM_MODEL=<model id> POESIA_LLM_KEY=<your key>`.
   The agent needs a model that supports tool calls.
3. **Any OpenAI-compatible endpoint**: `POESIA_LLM_URL`, `POESIA_LLM_MODEL`, `POESIA_LLM_KEY` (OpenAI, Azure's v1
   endpoint, llama.cpp). A local Ollama works too (`POESIA_LLM_URL=http://localhost:11434/v1`), but only quickly with
   an NVIDIA GPU of 6-8 GB: on a GPU like an RTX 3070, gemma4:e4b answered in about 7 s a question; without one, expect
   minutes. The model must support tool calls for the agent.

## Ask

```bash
python -m evalkit.cli.agent --stack lite "How many evaluation runs are recorded?"
python -m evalkit.cli.rag --stack lite ask "Under which licence is the PoesIA engine released?"
python -m evalkit.cli.agent --stack lite --eval evalkit/questions/demo/agent_demo.json   # 5 demo questions
```

## What is in the data

- **Tables** (`evalkit/data/lite/tables/`, Parquet): the evaluation runs of PoesIA's poetry models from its MLflow
  record: scores per run and language (metre pass rate, rhyme accuracy, syllable deviation, poems scored), training
  curves, run settings (base model, adapter, quantisation, LoRA settings, seed, commit) and data-check counts. Numbers,
  settings and names only: no poem text, no prompts, no personal data.
- **Docs** (`evalkit/data/lite/docs_chunks.jsonl`): the public PoesIA engine's guides and `docs/` at one commit, split at
  headings (1,250 chunks of 51 files, at commit `a718a95`). Shipped with a release; from source, build it once:
  `git clone --filter=blob:none https://github.com/OomAngel/poesia.git` and
  `python -m evalkit.cli.rag --stack lite index --repo poesia --commit a718a95`.

## How well it works (measured on the developer's held-out questions)

- **Retrieval, BM25 (the default):** the file holding the answer was among the top 5 for 86 of 100 questions (MRR
  0.751). A hybrid with dense vectors found 92 (open retriever) and Azure AI Search 88. Dense retrieval here is
  optional: `pip install -r evalkit/requirements-lite-dense.txt` and `POESIA_LITE_DENSE=BAAI/bge-m3` (about 2.2 GB on
  first use; the chunk vectors ship prebuilt).
- **Answers:** quality depends on the model you bring. With the same retrieval, a 4-bit gemma4:e4b and gpt-4.1-mini
  scored within 3 points of each other on 120 questions; gpt-4.1-mini tended to invent answers, gemma to decline.

## Limits

The agent only reads (one SELECT over four tables, row-capped; everything else is refused). Answers come from the
model you choose and can be wrong; the agent lists the queries it ran so you can check. The questions you ask, the
table rows and the doc passages are sent to your model's provider.

## Licence

MIT.
