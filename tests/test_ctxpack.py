"""Unit tests for ctxpack."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ctxpack import BM25Index, ContextPacker, MarkdownChunker
from ctxpack.cli import main as cli_main


class TestMarkdownChunker(unittest.TestCase):
    def test_preserves_heading_hierarchy_and_fenced_code(self) -> None:
        doc = (
            "# Auth\n\n"
            "Use bearer tokens for all requests.\n\n"
            "## Refresh Flow\n\n"
            "```python\n"
            "def refresh(token: str) -> str:\n"
            "    return token + '_new'\n"
            "```\n"
        )
        chunker = MarkdownChunker(max_chars=400, overlap_chars=40)
        chunks = chunker.chunk_text(doc, source="auth.md")

        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].heading_path, ("Auth",))
        code_chunks = [c for c in chunks if "def refresh" in c.text]
        self.assertEqual(len(code_chunks), 1)
        self.assertEqual(code_chunks[0].heading_path, ("Auth", "Refresh Flow"))
        self.assertIn("```python", code_chunks[0].text)
        self.assertIn("```", code_chunks[0].text)

    def test_invalid_parameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            MarkdownChunker(max_chars=0)
        with self.assertRaises(ValueError):
            MarkdownChunker(max_chars=100, overlap_chars=100)


class TestBM25AndPacker(unittest.TestCase):
    def test_bm25_ranks_relevant_chunk_first_and_respects_budget(self) -> None:
        chunker = MarkdownChunker(max_chars=300, overlap_chars=0)
        chunks = chunker.chunk_text(
            "# Rate Limits\n\nAPI keys allow 60 requests per minute.\n\n"
            "# Billing\n\nInvoices are generated monthly in USD.",
            source="docs.md",
        )
        index = BM25Index()
        index.add_chunks(chunks)

        hits = index.search("requests per minute rate limits", top_k=5)
        self.assertTrue(hits)
        self.assertIn("Rate Limits", hits[0].chunk.breadcrumb)

        packed = ContextPacker(token_budget=30).pack(hits)
        self.assertLessEqual(packed.estimated_tokens, 30)
        self.assertIn("<context>", packed.render())


class TestCLI(unittest.TestCase):
    def test_cli_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc_path = Path(tmp) / "guide.md"
            doc_path.write_text("# Setup\n\nInstall Python 3.11 and run tests.", encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = cli_main([tmp, "install python", "--budget", "200", "--json"])

            self.assertEqual(exit_code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["query"], "install python")
            self.assertEqual(len(payload["items"]), 1)
            self.assertEqual(payload["items"][0]["source"], "guide.md")


if __name__ == "__main__":
    unittest.main()
