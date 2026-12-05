"""Command-line interface for ctxpack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .bm25 import BM25Index
from .chunker import MarkdownChunker
from .packer import ContextPacker

_SUPPORTED_EXTS = {".md", ".markdown", ".txt", ".py", ".rst"}


def _collect_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in _SUPPORTED_EXTS
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctxpack",
        description="Chunk local docs, rank with BM25, and pack context within a token budget.",
    )
    parser.add_argument("path", help="File or directory of documents to index")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--max-chars", type=int, default=800, help="Max characters per chunk")
    parser.add_argument("--overlap", type=int, default=80, help="Overlap characters between chunks")
    parser.add_argument("--top-k", type=int, default=8, help="Candidate chunks to retrieve")
    parser.add_argument("--budget", type=int, default=1500, help="Max estimated token budget")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of XML blocks")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    root = Path(args.path)
    if not root.exists():
        parser.error(f"Path does not exist: {root}")

    chunker = MarkdownChunker(max_chars=args.max_chars, overlap_chars=args.overlap)
    index = BM25Index()

    for file_path in _collect_files(root):
        text = file_path.read_text(encoding="utf-8", errors="replace")
        rel = str(file_path.relative_to(root) if root.is_dir() else file_path.name)
        index.add_chunks(chunker.chunk_text(text, source=rel))

    hits = index.search(args.query, top_k=args.top_k)
    packed = ContextPacker(token_budget=args.budget).pack(hits)

    if args.json:
        payload = {
            "query": args.query,
            "estimated_tokens": packed.estimated_tokens,
            "token_budget": packed.token_budget,
            "dropped_count": packed.dropped_count,
            "items": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "source": item.chunk.source,
                    "heading_path": list(item.chunk.heading_path),
                    "score": item.score,
                    "text": item.chunk.text,
                }
                for item in packed.items
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(packed.render())

    return 0
