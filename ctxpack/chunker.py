"""Structure-aware Markdown and plain-text chunker."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A single document chunk with structural metadata."""

    chunk_id: str
    source: str
    text: str
    heading_path: tuple[str, ...]
    index: int

    @property
    def breadcrumb(self) -> str:
        """Return a human-readable heading path."""
        return " > ".join(self.heading_path) if self.heading_path else "(root)"


def _make_chunk_id(source: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}:{index}:{text}".encode("utf-8")).hexdigest()
    return digest[:16]


class MarkdownChunker:
    """Split Markdown documents into chunks while preserving headings and code fences."""

    def __init__(self, max_chars: int = 800, overlap_chars: int = 80) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk_text(self, text: str, source: str = "<memory>") -> list[Chunk]:
        """Split *text* into ordered :class:`Chunk` instances."""
        if not text.strip():
            return []

        blocks = self._parse_blocks(text)
        chunks: list[Chunk] = []
        buffer: list[str] = []
        buffer_len = 0
        current_headings: tuple[str, ...] = ()

        def flush() -> None:
            nonlocal buffer, buffer_len
            joined = "\n\n".join(buffer).strip()
            if not joined:
                buffer = []
                buffer_len = 0
                return
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(source, idx, joined),
                    source=source,
                    text=joined,
                    heading_path=current_headings,
                    index=idx,
                )
            )
            if self.overlap_chars > 0:
                tail = joined[-self.overlap_chars :].lstrip()
                buffer = [tail] if tail else []
                buffer_len = len(tail)
            else:
                buffer = []
                buffer_len = 0

        for heading_path, block_text in blocks:
            if heading_path != current_headings and buffer:
                flush()
                buffer = []
                buffer_len = 0
            current_headings = heading_path

            if len(block_text) > self.max_chars:
                if buffer:
                    flush()
                    buffer = []
                    buffer_len = 0
                for piece in self._split_oversized(block_text):
                    idx = len(chunks)
                    chunks.append(
                        Chunk(
                            chunk_id=_make_chunk_id(source, idx, piece),
                            source=source,
                            text=piece,
                            heading_path=current_headings,
                            index=idx,
                        )
                    )
                continue

            added_len = len(block_text) + (2 if buffer else 0)
            if buffer and buffer_len + added_len > self.max_chars:
                flush()

            buffer.append(block_text)
            buffer_len = sum(len(item) for item in buffer) + max(0, len(buffer) - 1) * 2

        if buffer:
            flush()

        return chunks

    def _parse_blocks(self, text: str) -> list[tuple[tuple[str, ...], str]]:
        """Group lines into logical blocks (paragraphs, headings, or fenced code)."""
        blocks: list[tuple[tuple[str, ...], str]] = []
        heading_stack: list[tuple[int, str]] = []
        paragraph: list[str] = []
        code_lines: list[str] = []
        in_fence = False
        fence_marker = ""

        def current_path() -> tuple[str, ...]:
            return tuple(title for _, title in heading_stack)

        def flush_paragraph() -> None:
            if paragraph:
                blocks.append((current_path(), "\n".join(paragraph).strip()))
                paragraph.clear()

        for raw_line in text.splitlines():
            fence_match = _FENCE_RE.match(raw_line)
            if in_fence:
                code_lines.append(raw_line)
                if fence_match and fence_match.group(1) == fence_marker:
                    blocks.append((current_path(), "\n".join(code_lines)))
                    code_lines.clear()
                    in_fence = False
                    fence_marker = ""
                continue

            if fence_match:
                flush_paragraph()
                in_fence = True
                fence_marker = fence_match.group(1)
                code_lines.append(raw_line)
                continue

            heading_match = _HEADING_RE.match(raw_line)
            if heading_match:
                flush_paragraph()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                blocks.append((current_path(), raw_line.strip()))
                continue

            if not raw_line.strip():
                flush_paragraph()
            else:
                paragraph.append(raw_line)

        flush_paragraph()
        if code_lines:
            blocks.append((current_path(), "\n".join(code_lines)))

        return [item for item in blocks if item[1]]

    def _split_oversized(self, text: str) -> list[str]:
        """Hard-split an oversized block with overlap."""
        step = self.max_chars - self.overlap_chars
        pieces: list[str] = []
        start = 0
        while start < len(text):
            piece = text[start : start + self.max_chars].strip()
            if piece:
                pieces.append(piece)
            if start + self.max_chars >= len(text):
                break
            start += step
        return pieces
