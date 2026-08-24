# rag_codebase

A command-line RAG pipeline for asking questions about a local code repository. It walks the repo, splits files into line-ranged chunks, embeds them, and searches with FAISS. Answers come back with `[file:LINE]` citations that are checked against the retrieved context before you see them.

There is also an eval harness that scores RAG answers against a no-retrieval baseline.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
source .venv/bin/activate     # macOS and Linux
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your key:

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

The key is only needed for `ask` and for the eval harness. Embedding and search run offline with sentence-transformers by default.

## Pipeline

Four steps build the index. Each writes into `artifacts/`.

```bash
python cli.py ingest --repo /path/to/repo --out artifacts/manifest.jsonl
python cli.py chunk  --manifest artifacts/manifest.jsonl --out artifacts/chunks.jsonl
python cli.py embed  --chunks artifacts/chunks.jsonl
python cli.py index  --emb artifacts/embeddings.npy --out artifacts/index.faiss
```

`ingest` skips binaries, lockfiles, vendored directories, and anything over `--max-bytes`. `chunk` uses an 80-line window with 20 lines of overlap, so a function that straddles a boundary still lands whole in one chunk. Tune with `--max-lines` and `--overlap`.

## Querying

Search returns raw chunks with scores:

```bash
python cli.py search --q "where is the model trained?" --top-k 5
```

Ask sends them to a chat model:

```bash
python cli.py ask --q "where is the model trained?" --mode rag --show-context
```

Pass `--mode vanilla` to ask the same question with no retrieval. That is the baseline the eval compares against.

Every citation in a RAG answer is validated against the lines that were actually retrieved. Range citations like `[file:10-20]` are rejected outright, and a line number the model invented raises instead of being returned.

## Embedding providers

`--provider st` (default) uses `sentence-transformers/all-MiniLM-L6-v2` locally. `--provider openai` uses `text-embedding-3-small` and costs money.

Whatever you embed with, you must query with. Vectors from different models are not comparable, and FAISS will happily return nonsense rather than error.

## Eval

Build a question set from the chunks, then grade both modes:

```bash
python -m eval.build_queries --chunks artifacts/chunks.jsonl --max-q 50
python -m eval.run_eval --k 5 --verbose --save artifacts/eval_debug.json
```

Questions are generated from syntactic patterns in the code, so the relevant chunk is known and retrieval can be scored directly. You get Recall@k and MRR for retrieval, plus answer accuracy from an LLM judge.

The judge runs behind a set of deterministic checks. Missing citations, range citations where line citations were required, and citations pointing at lines outside the reference context all fail before the judge's opinion is taken into account. `final_correct` is the field that reflects both.

## Layout

```
app/ingest.py       repo walk and file filtering
app/chunk.py        line-window chunking
app/embed.py        sentence-transformers and OpenAI embeddings
app/index_faiss.py  FAISS index build, save, load
app/retrieve.py     query embedding and top-k search
app/answer.py       prompts, LLM call, citation validation
eval/               query generation, LLM judge, retrieval metrics
cli.py              subcommands for the whole pipeline
```

`artifacts/` is gitignored. It holds generated indexes and absolute paths from whatever repo you last ingested.
