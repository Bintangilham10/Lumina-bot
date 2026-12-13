"""Tests for document splitting utilities."""

from __future__ import annotations

import unittest

from langchain_core.documents import Document

from core.splitter import split_documents


class SplitterTests(unittest.TestCase):
    def test_split_documents_rejects_empty_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "No documents"):
            split_documents([])

    def test_split_documents_rejects_invalid_chunk_settings(self) -> None:
        documents = [Document(page_content="Alpha beta", metadata={})]

        with self.assertRaisesRegex(ValueError, "chunk_size"):
            split_documents(documents, chunk_size=0)
        with self.assertRaisesRegex(ValueError, "chunk_overlap"):
            split_documents(documents, chunk_overlap=-1)
        with self.assertRaisesRegex(ValueError, "smaller than chunk_size"):
            split_documents(documents, chunk_size=100, chunk_overlap=100)

    def test_split_documents_adds_chunk_metadata(self) -> None:
        documents = [
            Document(
                page_content="Alpha beta gamma delta epsilon zeta eta theta iota kappa",
                metadata={"source": "sample.pdf"},
            )
        ]

        chunks = split_documents(documents, chunk_size=20, chunk_overlap=5)

        self.assertGreaterEqual(len(chunks), 2)
        for index, chunk in enumerate(chunks, start=1):
            self.assertEqual(chunk.metadata["chunk"], index)
            self.assertEqual(chunk.metadata["total_chunks"], len(chunks))
            self.assertEqual(chunk.metadata["source"], "sample.pdf")

    def test_split_documents_respects_question_mark_separators(self) -> None:
        doc = Document(page_content="Apa kabar? Saya baik-baik saja! Terima kasih.")
        chunks = split_documents([doc], chunk_size=20, chunk_overlap=0)
        self.assertTrue(len(chunks) >= 2)

    def test_chunk_limit_stops_overlapping_splits_and_applies_across_pages(self) -> None:
        doc = Document(page_content="a" * 25)
        with self.assertRaisesRegex(ValueError, "chunks"):
            split_documents([doc], chunk_size=20, chunk_overlap=19, max_chunks=2)
        with self.assertRaisesRegex(ValueError, "chunks"):
            split_documents([doc, doc], chunk_size=30, chunk_overlap=0, max_chunks=1)
        self.assertEqual(len(split_documents([doc, doc], max_chunks=2)), 2)


if __name__ == "__main__":
    unittest.main()
