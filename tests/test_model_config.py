"""Tests for model configuration helpers."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from core.chatbot import (
    DEFAULT_CHAT_MODEL,
    create_llm,
    create_qa_chain,
    resolve_chat_model,
)
from core.embedder import DEFAULT_EMBEDDING_MODEL, create_embeddings, resolve_embedding_model


class ModelConfigTests(unittest.TestCase):
    @patch.dict(os.environ, {"GOOGLE_API_KEY": "offline"}, clear=True)
    def test_default_clients_are_valid_without_a_network_call(self) -> None:
        self.assertEqual(create_llm().model, "gemini-3.6-flash")
        self.assertEqual(create_embeddings().model, "gemini-embedding-001")

    @patch("core.chatbot.ChatGoogleGenerativeAI")
    def test_temperature_only_for_models_with_adjustable_sampling(self, constructor) -> None:
        create_llm("gemini-3.6-flash", temperature=0.4)
        constructor.assert_called_with(model="gemini-3.6-flash")
        create_llm("gemini-3.5-flash-lite", temperature=0.4)
        constructor.assert_called_with(model="gemini-3.5-flash-lite", temperature=0.4)

    def test_chat_model_uses_default_without_override(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_chat_model(), DEFAULT_CHAT_MODEL)

    def test_chat_model_prefers_explicit_value(self) -> None:
        with patch.dict(os.environ, {"GEMINI_CHAT_MODEL": "env-model"}, clear=True):
            self.assertEqual(resolve_chat_model("explicit-model"), "explicit-model")

    def test_chat_model_uses_environment_override(self) -> None:
        with patch.dict(os.environ, {"GEMINI_CHAT_MODEL": " env-model "}, clear=True):
            self.assertEqual(resolve_chat_model(), "env-model")

    def test_embedding_model_uses_default_without_override(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_embedding_model(), DEFAULT_EMBEDDING_MODEL)

    def test_embedding_model_prefers_explicit_value(self) -> None:
        with patch.dict(os.environ, {"GEMINI_EMBEDDING_MODEL": "env-model"}, clear=True):
            self.assertEqual(resolve_embedding_model("explicit-model"), "explicit-model")

    def test_embedding_model_uses_environment_override(self) -> None:
        with patch.dict(os.environ, {"GEMINI_EMBEDDING_MODEL": " env-model "}, clear=True):
            self.assertEqual(resolve_embedding_model(), "env-model")

    def test_create_qa_chain_rejects_non_positive_retrieval_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "retrieval k"):
            create_qa_chain(object(), k=0)  # type: ignore[arg-type]

    def test_create_qa_chain_rejects_out_of_range_min_relevance_score(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_relevance_score"):
            create_qa_chain(
                object(),  # type: ignore[arg-type]
                k=1,
                min_relevance_score=1.1,
            )
        with self.assertRaisesRegex(ValueError, "min_relevance_score"):
            create_qa_chain(
                object(),  # type: ignore[arg-type]
                k=1,
                min_relevance_score=-0.1,
            )

    def test_create_llm_rejects_out_of_range_temperature(self) -> None:
        with self.assertRaisesRegex(ValueError, "temperature"):
            create_llm(temperature=1.1)
        with self.assertRaisesRegex(ValueError, "temperature"):
            create_llm(temperature=-0.1)

    def test_embedding_batch_size_resolution(self) -> None:
        from core.embedder import DEFAULT_EMBEDDING_BATCH_SIZE, resolve_embedding_batch_size
        self.assertEqual(resolve_embedding_batch_size(50), 50)
        with patch.dict(os.environ, {"LUMINA_EMBEDDING_BATCH_SIZE": "250"}, clear=True):
            self.assertEqual(resolve_embedding_batch_size(), 250)
        with patch.dict(os.environ, {"LUMINA_EMBEDDING_BATCH_SIZE": "invalid"}, clear=True):
            self.assertEqual(resolve_embedding_batch_size(), DEFAULT_EMBEDDING_BATCH_SIZE)


if __name__ == "__main__":
    unittest.main()
