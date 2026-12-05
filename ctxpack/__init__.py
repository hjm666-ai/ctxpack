"""ctxpack: Structure-aware chunking, BM25 retrieval, and token-budget context packing."""

from .bm25 import BM25Index, SearchResult
from .chunker import Chunk, MarkdownChunker
from .packer import ContextPacker, PackedContext

__all__ = [
    "BM25Index",
    "Chunk",
    "ContextPacker",
    "MarkdownChunker",
    "PackedContext",
    "SearchResult",
]

__version__ = "0.1.0"
