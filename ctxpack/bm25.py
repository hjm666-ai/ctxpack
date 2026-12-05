"""Pure-Python BM25Okapi inverted-index retriever."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with lightweight stopword filtering."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A ranked retrieval hit."""

    chunk: Chunk
    score: float


class BM25Index:
    """In-memory BM25Okapi index over :class:`Chunk` objects."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._doc_freqs: dict[str, int] = defaultdict(int)
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._doc_lengths: list[int] = []
        self._total_tokens = 0

    def __len__(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Index a batch of chunks."""
        for chunk in chunks:
            doc_idx = len(self._chunks)
            combined = f"{chunk.breadcrumb} {chunk.text}"
            tokens = tokenize(combined)
            counts = Counter(tokens)

            self._chunks.append(chunk)
            self._doc_lengths.append(len(tokens))
            self._total_tokens += len(tokens)

            for term, freq in counts.items():
                self._doc_freqs[term] += 1
                self._postings[term].append((doc_idx, freq))

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return up to *top_k* chunks ranked by BM25Okapi score."""
        if top_k <= 0 or not self._chunks:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        num_docs = len(self._chunks)
        avg_dl = self._total_tokens / num_docs if self._total_tokens else 1.0
        scores: dict[int, float] = defaultdict(float)

        for term in set(query_terms):
            df = self._doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            for doc_idx, tf in self._postings[term]:
                dl = self._doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            SearchResult(chunk=self._chunks[doc_idx], score=round(score, 6))
            for doc_idx, score in ranked
        ]
