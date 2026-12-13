"""Text chunking utilities."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.helpers import DocumentLimitError, validate_document_limits


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


class _BoundedSplitter(RecursiveCharacterTextSplitter):
    """Stop merging a long section as soon as it exhausts the chunk budget."""

    def __init__(self, max_chunks: int, **kwargs):
        super().__init__(**kwargs)
        self.max_chunks = max_chunks
        self.produced = 0

    def _join_docs(self, docs: list[str], separator: str) -> str | None:
        chunk = super()._join_docs(docs, separator)
        if chunk is not None:
            self.produced += 1
            validate_document_limits(0, self.produced, max_chunks=self.max_chunks)
        return chunk


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    *,
    max_chunks: int = 0,
) -> list[Document]:
    """Split documents into overlapping chunks for retrieval."""
    if not documents:
        raise ValueError("No documents were provided for splitting.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = _BoundedSplitter(
        max_chunks=max_chunks,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""],
    )
    chunks: list[Document] = []
    for document in documents:
        # Do not expand very large text into a list of individual characters.
        remaining = chunk_size * (max_chunks - len(chunks))
        text = document.page_content
        if max_chunks > 0 and len(text) > remaining and sum(not c.isspace() for c in text) > remaining:
            raise DocumentLimitError(f"Document exceeds the configured limit of {max_chunks} chunks.")
        chunks.extend(splitter.split_documents([document]))
        validate_document_limits(0, len(chunks), max_chunks=max_chunks)
        splitter.produced = len(chunks)

    for index, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk"] = index
        chunk.metadata["total_chunks"] = len(chunks)

    return chunks
