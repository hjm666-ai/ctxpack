"""Token-budget-aware context packer and prompt renderer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .bm25 import SearchResult


def default_token_estimator(text: str) -> int:
    """Estimate token count using a conservative ~4 chars/token heuristic."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


@dataclass(frozen=True, slots=True)
class PackedContext:
    """Selected search hits that fit within the configured token budget."""

    items: tuple[SearchResult, ...]
    estimated_tokens: int
    token_budget: int
    dropped_count: int

    def render(self) -> str:
        """Render packed chunks as structured context blocks for LLM prompts."""
        if not self.items:
            return "<context empty=\"true\" />"

        blocks: list[str] = []
        for hit in self.items:
            chunk = hit.chunk
            blocks.append(
                f'<chunk id="{chunk.chunk_id}" source="{chunk.source}" '
                f'section="{chunk.breadcrumb}" score="{hit.score:.4f}">\n'
                f"{chunk.text}\n"
                "</chunk>"
            )
        return "<context>\n" + "\n\n".join(blocks) + "\n</context>"


class ContextPacker:
    """Select ranked chunks up to a strict token budget."""

    def __init__(
        self,
        token_budget: int = 1500,
        estimator: Callable[[str], int] = default_token_estimator,
    ) -> None:
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        self.token_budget = token_budget
        self.estimator = estimator

    def pack(self, results: list[SearchResult]) -> PackedContext:
        """Greedily pack highest-scoring unique chunks within *token_budget*."""
        selected: list[SearchResult] = []
        seen_ids: set[str] = set()
        used_tokens = 0
        dropped = 0

        for hit in results:
            if hit.chunk.chunk_id in seen_ids:
                continue
            seen_ids.add(hit.chunk.chunk_id)

            cost = self.estimator(hit.chunk.text)
            if used_tokens + cost <= self.token_budget:
                selected.append(hit)
                used_tokens += cost
            else:
                dropped += 1

        return PackedContext(
            items=tuple(selected),
            estimated_tokens=used_tokens,
            token_budget=self.token_budget,
            dropped_count=dropped,
        )
