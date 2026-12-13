"""Tests for shared helper utilities."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from utils.helpers import (
    clean_text,
    document_collection_name,
    ensure_directory,
    file_sha256,
    is_supported_file,
    load_environment,
    safe_collection_name,
    supported_extensions_text,
    validate_document_limits,
    validate_file_size,
)


class HelperTests(unittest.TestCase):
    def test_clean_text_normalizes_whitespace(self) -> None:
        text = "  Hello\tworld\n\n\nSecond   line\x00  "

        self.assertEqual(clean_text(text), "Hello world\n\nSecond line")

    def test_clean_text_normalizes_windows_line_endings(self) -> None:
        text = " First line \r\n  Second line\rThird line "

        self.assertEqual(clean_text(text), "First line\nSecond line\nThird line")

    def test_clean_text_normalizes_unicode_spaces_and_bom(self) -> None:
        text = "\ufeffHello\xa0world\u200b and peace"

        self.assertEqual(clean_text(text), "Hello world and peace")

    def test_clean_text_handles_none_and_empty(self) -> None:
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text(""), "")

    def test_clean_text_returns_empty_for_whitespace_only(self) -> None:
        self.assertEqual(clean_text("   \t\n  "), "")

    def test_safe_collection_name_normalizes_text_parts(self) -> None:
        name = safe_collection_name(["Lumina Doc", "File #1", "!!!"])

        self.assertEqual(name, "lumina-doc-file-1")

    def test_safe_collection_name_enforces_minimum_length(self) -> None:
        self.assertEqual(safe_collection_name(["x"]), "lumina-x")

    def test_safe_collection_name_handles_all_special_characters(self) -> None:
        name = safe_collection_name(["!!!", "@@@"])
        self.assertTrue(len(name) >= 3)
        self.assertFalse(name.startswith("-"))
        self.assertFalse(name.endswith("-"))

    def test_safe_collection_name_truncates_at_63_characters(self) -> None:
        long_parts = ["a" * 40, "b" * 40]
        name = safe_collection_name(long_parts)
        self.assertLessEqual(len(name), 63)

    def test_document_collection_name_includes_hash_and_chunk_settings(self) -> None:
        name = document_collection_name(
            "Very Long Document Name",
            "abcdef1234567890fedcba",
            1200,
            180,
            "gemini-embedding-2",
        )

        self.assertRegex(name, r"^lumina-v\d+-[0-9a-f]{48}$")
        for digest, size, overlap, model in (
            ("abcdef1234567890aaaa", 1200, 180, "gemini-embedding-2"),
            ("abcdef1234567890fedcba", 900, 180, "gemini-embedding-2"),
            ("abcdef1234567890fedcba", 1200, 100, "gemini-embedding-2"),
            ("abcdef1234567890fedcba", 1200, 180, "gemini-embedding-001"),
        ):
            self.assertNotEqual(name, document_collection_name("doc", digest, size, overlap, model))
        self.assertNotIn("very-long-document-name", name)

    def test_document_collection_name_does_not_depend_on_filename(self) -> None:
        first = document_collection_name(
            "Private Report",
            "abcdef1234567890fedcba",
            1200,
            180,
            "gemini-embedding-2",
        )
        second = document_collection_name(
            "Different Sensitive Name",
            "abcdef1234567890fedcba",
            1200,
            180,
            "gemini-embedding-2",
        )

        self.assertEqual(first, second)
        self.assertNotIn("private", first)
        self.assertNotIn("different-sensitive-name", first)

    def test_validate_file_size_rejects_files_over_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds"):
            validate_file_size((2 * 1024 * 1024) + 1, max_file_size_mb=2)

        validate_file_size(10 * 1024 * 1024, max_file_size_mb=0)

    def test_validate_document_limits_rejects_large_documents(self) -> None:
        with self.assertRaisesRegex(ValueError, "pages/sections"):
            validate_document_limits(
                total_pages=11,
                total_chunks=10,
                max_pages=10,
                max_chunks=20,
            )

        with self.assertRaisesRegex(ValueError, "chunks"):
            validate_document_limits(
                total_pages=1,
                total_chunks=21,
                max_pages=10,
                max_chunks=20,
            )

        validate_document_limits(
            total_pages=1000,
            total_chunks=1000,
            max_pages=0,
            max_chunks=0,
        )

    def test_validate_file_size_allows_exactly_at_limit(self) -> None:
        validate_file_size(2 * 1024 * 1024, max_file_size_mb=2)

    def test_supported_file_detection_is_case_insensitive(self) -> None:
        self.assertTrue(is_supported_file("Document.PDF"))
        self.assertTrue(is_supported_file("Document.Docx"))
        self.assertTrue(is_supported_file("Document.EPUB"))
        self.assertTrue(is_supported_file("Document.txt"))
        self.assertTrue(is_supported_file("Document.MD"))
        self.assertFalse(is_supported_file("Document.xyz"))

    def test_file_sha256_hashes_file_content(self) -> None:
        content = b"Lumina Doc hash test"
        expected_hash = hashlib.sha256(content).hexdigest()

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp_dir:
            path = Path(temp_dir) / "sample.txt"
            path.write_bytes(content)

            self.assertEqual(file_sha256(path), expected_hash)

    def test_supported_extensions_text_returns_comma_separated_list(self) -> None:
        text = supported_extensions_text()
        self.assertIn(".pdf", text)
        self.assertIn(".docx", text)
        self.assertIn(",", text)

    def test_ensure_directory_creates_and_returns_path(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp_dir:
            target = Path(temp_dir) / "sub" / "deep"
            result = ensure_directory(target)
            self.assertTrue(result.is_dir())
            self.assertEqual(result, target)

    def test_load_environment_raises_when_api_key_missing(self) -> None:
        import os
        from unittest.mock import patch as mock_patch
        with mock_patch.dict(os.environ, {}, clear=True), mock_patch("utils.helpers.load_dotenv"):
            with self.assertRaisesRegex(RuntimeError, "GOOGLE_API_KEY"):
                load_environment()

    def test_load_environment_strips_quotes_from_api_key(self) -> None:
        import os
        from unittest.mock import patch as mock_patch
        with mock_patch.dict(os.environ, {"GOOGLE_API_KEY": "  'my-key'  "}, clear=True):
            key = load_environment()
            self.assertEqual(key, "my-key")


if __name__ == "__main__":
    unittest.main()
