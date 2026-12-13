"""Offline Streamlit interactions with real document parsing and Chroma retrieval."""

from __future__ import annotations

import gc
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import streamlit as st
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from app import get_cached_vector_store


class WebFlowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "PYTHON_DOTENV_DISABLED": "1",
            "GOOGLE_API_KEY": "offline",
            "GEMINI_CHAT_MODEL": "gemini-3.5-flash-lite",
            "LUMINA_APP_PASSWORD": "",
            "LUMINA_AUDIT_LOG_PATH": "",
            "LUMINA_MAX_INDEXES_PER_MINUTE": "5",
            "LUMINA_MAX_GLOBAL_INDEXES_PER_MINUTE": "30",
        }))
        self.enterContext(patch("utils.security._global_index_timestamps", []))
        self.embeddings = MagicMock()
        self.embeddings.embed_documents.side_effect = lambda texts: [[1.0, 0.5] for _ in texts]
        self.embeddings.embed_query.return_value = [1.0, 0.5]
        self.llm = MagicMock()
        self.llm.stream.side_effect = lambda prompt: iter(["Jawaban [1]"])
        self.enterContext(patch("core.embedder.create_embeddings", return_value=self.embeddings))
        self.enterContext(patch("core.chatbot.create_llm", return_value=self.llm))
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)

    def run_app(self):
        path = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(path), default_timeout=20).run()
        self.assertFalse(at.exception)
        return at

    def upload(self, at, name="catatan.txt"):
        at.get("file_uploader")[0].upload(name, b"Materi contoh.", "text/plain").run()
        self.assertFalse(at.exception)

    def test_rejected_and_failed_questions_never_enter_next_turn(self):
        at = self.run_app()
        self.upload(at)
        at.chat_input[0].set_value("X" * 4001).run()
        self.assertTrue(at.warning)
        self.embeddings.embed_query.assert_not_called()
        self.assertEqual(at.session_state.question_timestamps, [])

        self.llm.stream.side_effect = [RuntimeError("simulated"), iter(["Jawaban [1]"])]
        at.chat_input[0].set_value("defective").run()
        self.assertTrue(at.error)
        self.assertEqual(at.session_state.messages, [])
        at.chat_input[0].set_value("Bagaimana?").run()
        self.embeddings.embed_query.assert_called_with("Bagaimana?")
        prompt = self.llm.stream.call_args.args[0]
        self.assertNotIn("defective", prompt)
        self.assertNotIn("XXX", prompt)
        self.assertEqual(len(at.session_state.messages), 2)

    def test_download_is_current_and_settings_preserve_history(self):
        at = self.run_app()
        self.upload(at)
        with patch.object(st.sidebar, "download_button", wraps=st.sidebar.download_button) as download:
            at.chat_input[0].set_value("Apa isinya?").run()
            self.assertEqual(len(at.get("download_button")), 1)
            exported = download.call_args.kwargs["data"]
            self.assertIn("Jawaban [1]", exported)
            self.assertIn("[1] catatan.txt", exported)
            self.assertIn("catatan.txt", at.session_state.messages[-1]["sources"][0])
            at.chat_input[0].set_value("Pertanyaan kedua").run()
            self.assertIn("Pertanyaan kedua", download.call_args.kwargs["data"])

        next(s for s in at.slider if s.label == "Temperature").set_value(0.65).run()
        self.assertEqual(at.session_state.document_meta["temperature"], 0.65)
        self.assertEqual(len(at.session_state.messages), 4)
        self.assertEqual(len(at.session_state.index_timestamps), 1)
        self.embeddings.embed_documents.assert_called_once()
        at.get("file_uploader")[0].clear().run()
        self.assertIsNone(at.session_state.qa_chain)
        self.assertEqual(at.session_state.messages, [])
        self.assertFalse(at.get("download_button"))

    def test_expiry_immediately_shows_login_and_discards_old_document(self):
        os.environ["LUMINA_APP_PASSWORD"] = "test-code"
        os.environ["LUMINA_SESSION_LIFETIME_MINUTES"] = "1"
        at = self.run_app()
        at.text_input[0].set_value("test-code")
        at.button[0].click().run()
        self.upload(at)
        self.assertIsNotNone(at.session_state.document_meta)
        at.session_state.auth_timestamp = 0
        at.run()
        self.assertFalse(at.session_state.authenticated)
        self.assertEqual(len(at.text_input), 1)
        self.assertIsNone(at.session_state.qa_chain)
        self.assertIsNone(at.session_state.document_meta)

    def test_same_bytes_are_shared_only_for_equivalent_parsers(self):
        data = b"# Alpha\nFirst part\n# Beta\nSecond part"
        at = self.run_app()
        for name, count in (("book.txt", 1), ("alias.txt", 1), ("book.md", 2)):
            at.get("file_uploader")[0].set_value((name, data, "text/plain")).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state.document_meta["total_pages"], count)
            self.assertEqual(len(at.session_state.qa_chain.vector_store.get()["ids"]), count)
            at.chat_input[0].set_value("Apa isinya?").run()
            self.assertIn(name, at.session_state.messages[-1]["source_lines"][0])
        self.assertEqual(self.embeddings.embed_documents.call_count, 2)

    def test_index_budget_is_checked_before_embedding(self):
        os.environ["LUMINA_MAX_INDEXES_PER_MINUTE"] = "1"
        at = self.run_app()
        self.upload(at)
        at.get("file_uploader")[0].clear().run()
        at.get("file_uploader")[0].upload("next.txt", b"Other content", "text/plain").run()
        self.assertIn("Terlalu banyak", at.error[0].value)
        self.embeddings.embed_documents.assert_called_once()

    def test_cache_eviction_does_not_duplicate_or_destroy_active_vectors(self):
        def lookup(index):
            chunk = Document(page_content=str(index), metadata={"filename": "private.txt"})
            return get_cached_vector_store(f"doc-{index}", "local", (chunk,))

        active = lookup(0)
        for index in range(1, 12):
            lookup(index)
        other = lookup(0)
        self.assertIsNot(active, other)
        self.assertEqual(active.get()["documents"], ["0"])
        self.assertEqual(other.get()["documents"], ["0"])
        self.assertNotIn("private.txt", str(other.get()["metadatas"]))
        first_name = active._collection.name
        del active
        gc.collect()
        self.assertNotIn(first_name, [item.name for item in other._client.list_collections()])
