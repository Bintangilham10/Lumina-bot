"""Tests for vector store helper utilities."""

from __future__ import annotations

import gc
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from core.embedder import create_vector_store, open_document_index, vector_store_document_count


class LocalEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.batches = []
        self.fail_on = None

    def embed_documents(self, texts):
        self.batches.append(len(texts))
        if len(self.batches) == self.fail_on:
            raise RuntimeError("Interrupted batch")
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, 0.5, 0.2]


class FakeCollection:
    def __init__(self, count: int) -> None:
        self._count = count

    def count(self) -> int:
        return self._count


class FakeStoreWithCollection:
    def __init__(self, count: int) -> None:
        self._collection = FakeCollection(count)


class FakeStoreWithGet:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids
        self.include: list[str] | None = None

    def get(self, include: list[str]) -> dict[str, list[str]]:
        self.include = include
        return {"ids": self.ids}


class EmbedderHelperTests(unittest.TestCase):
    def test_vector_store_document_count_prefers_collection_count(self) -> None:
        self.assertEqual(vector_store_document_count(FakeStoreWithCollection(7)), 7)

    def test_vector_store_document_count_falls_back_to_get(self) -> None:
        store = FakeStoreWithGet(["a", "b"])

        self.assertEqual(vector_store_document_count(store), 2)
        self.assertEqual(store.include, [])

    @patch.dict(os.environ, {"LUMINA_EMBEDDING_BATCH_SIZE": "2"})
    def test_create_vector_store_batches_documents(self) -> None:
        embeddings = LocalEmbeddings()
        chunks = [Document(page_content="Repeated paragraph") for _ in range(5)]
        with patch("core.embedder.create_embeddings", return_value=embeddings):
            store = create_vector_store(chunks, "test-col", persist_directory=None)
            self.assertEqual(embeddings.batches, [2, 2, 1])
            self.assertEqual(vector_store_document_count(store), 5)
            other = create_vector_store(chunks, "test-col", persist_directory=None, batch_size=5)
            self.assertEqual(embeddings.batches[-1], 5)
            self.assertEqual(set(store.get()["ids"]), set(other.get()["ids"]))
            self.assertEqual(vector_store_document_count(other), 5)
            client, name = other._client, other._collection.name
            del other
            gc.collect()
            self.assertNotIn(name, [item.name for item in client.list_collections()])
            self.assertEqual(vector_store_document_count(store), 5)

    def test_index_recovers_and_failed_rebuild_preserves_previous_generation(self) -> None:
        embeddings = LocalEmbeddings()
        chunks = [Document(page_content=text) for text in ("one", "two", "three")]
        with tempfile.TemporaryDirectory() as directory, patch(
            "core.embedder.create_embeddings", return_value=embeddings
        ):
            def open_index(rebuild=False):
                return open_document_index(
                    chunks, "test-index", directory, "local", batch_size=1, rebuild=rebuild
                )

            marker = Path(directory) / "test-index.current"
            embeddings.fail_on = 2
            with self.assertRaisesRegex(RuntimeError, "Interrupted"):
                open_index()
            self.assertFalse(marker.exists())

            store, reused = open_index()
            self.assertFalse(reused)
            self.assertEqual(vector_store_document_count(store), 3)
            generation = marker.read_text()
            embeddings.fail_on = len(embeddings.batches) + 2
            with self.assertRaisesRegex(RuntimeError, "Interrupted"):
                open_index(rebuild=True)
            self.assertEqual(marker.read_text(), generation)
            restored, reused = open_index()
            self.assertTrue(reused)
            self.assertEqual(vector_store_document_count(restored), 3)
            self.assertEqual(restored._client.count_collections(), 1)

            with patch.object(embeddings, "embed_documents", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    open_index(rebuild=True)
            self.assertEqual(marker.read_text(), generation)
            self.assertEqual(restored._client.count_collections(), 1)

            # Corrupt a published index while preserving its count.
            restored.delete(ids=[restored.get()["ids"][0]])
            restored.add_documents([Document(page_content="unrelated")], ids=["wrong"])
            repaired, reused = open_index()
            self.assertFalse(reused)
            self.assertCountEqual(repaired.get()["documents"], ["one", "two", "three"])
            self.assertNotEqual(marker.read_text(), generation)
            self.assertEqual(repaired._client.count_collections(), 1)

            rebuilt, reused = open_index(rebuild=True)
            self.assertFalse(reused)
            self.assertEqual(vector_store_document_count(rebuilt), 3)
            self.assertEqual(rebuilt._client.count_collections(), 1)

    def test_create_vector_store_rejects_empty_chunks(self) -> None:
        with self.assertRaisesRegex(ValueError, "No chunks were provided"):
            create_vector_store([], "test-col", persist_directory=None)


if __name__ == "__main__":
    unittest.main()

