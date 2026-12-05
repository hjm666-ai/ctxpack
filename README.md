# ctxpack

**Structure-aware Markdown chunker, pure-Python BM25Okapi retriever, and token-budget context packer for LLM & RAG pipelines.**

Zero external runtime dependencies — built entirely on the Python 3.10+ standard library.

## Why `ctxpack`?

Naive fixed-size text splitting breaks fenced code blocks, strips heading context, and wastes LLM context tokens on redundant passages. `ctxpack` solves this in three lightweight stages:

1. **Structure-Aware Chunking (`MarkdownChunker`)** — Tracks ATX heading hierarchy (`#` / `##` / `###`), preserves fenced code blocks (` ``` `) intact whenever possible, and emits deterministic SHA-256 chunk IDs with heading breadcrumbs.
2. **Pure-Python BM25Okapi Retrieval (`BM25Index`)** — Inverted-index lexical scoring with Robertson–Sparck Jones IDF smoothing, stopword filtering, and configurable `k1` / `b` parameters.
3. **Token-Budget Packing (`ContextPacker`)** — Greedily packs top-ranked chunks within a strict `token_budget`, deduplicates identical sources, and formats clean XML/Markdown prompt blocks.

## Installation

```bash
pip install -e .
```

Or copy the `ctxpack/` package directly into any Python 3.10+ project — no `pip` dependencies required.

## Quick Start (Python API)

```python
from ctxpack import MarkdownChunker, BM25Index, ContextPacker

docs = {
    "guide.md": "# Auth\n\nUse bearer tokens.\n\n## Refresh\n\nCall `/oauth/token` before expiry.",
    "limits.md": "# Rate Limits\n\nDefault quota is 60 requests per minute per API key.",
}

chunker = MarkdownChunker(max_chars=500, overlap_chars=60)
chunks = []
for source, text in docs.items():
    chunks.extend(chunker.chunk_text(text, source=source))

index = BM25Index()
index.add_chunks(chunks)

results = index.search("bearer token refresh", top_k=5)
packed = ContextPacker(token_budget=300).pack(results)

print(packed.render())
print(f"Used ~{packed.estimated_tokens} tokens across {len(packed.items)} chunks")
```

## CLI Usage

Query a local directory of Markdown or text files and pack the most relevant context within a token budget:

```bash
python -m ctxpack ./docs "how does token refresh work?" --budget 800 --top-k 5
```

Add `--json` for machine-readable output:

```bash
python -m ctxpack ./docs "rate limits" --budget 500 --json
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Project Layout

```text
ctxpack/
├── ctxpack/
│   ├── __init__.py      # Public API exports
│   ├── __main__.py      # `python -m ctxpack` entrypoint
│   ├── chunker.py       # Heading- & code-block-aware Markdown chunker
│   ├── bm25.py          # Pure-Python BM25Okapi inverted index
│   ├── packer.py        # Token-budget packer & prompt renderer
│   └── cli.py           # Command-line interface
├── tests/
│   └── test_ctxpack.py  # Unit test suite
├── .github/workflows/
│   └── ci.yml           # GitHub Actions matrix CI (Python 3.10-3.12)
├── pyproject.toml
└── LICENSE
```

## License

MIT
