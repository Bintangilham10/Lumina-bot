"""Embedding and vector store utilities."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import uuid
import weakref
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from utils.helpers import ensure_directory


EMBEDDING_MODEL_ENV_VAR = "GEMINI_EMBEDDING_MODEL"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_PERSIST_DIRECTORY = "chroma_db"
EMBEDDING_BATCH_SIZE_ENV_VAR = "LUMINA_EMBEDDING_BATCH_SIZE"
DEFAULT_EMBEDDING_BATCH_SIZE = 100


def resolve_embedding_batch_size(batch_size: int | None = None) -> int:
    """Resolve embedding batch size from parameter, environment, or default."""
    if batch_size is not None and batch_size > 0:
        return batch_size
    raw_value = os.getenv(EMBEDDING_BATCH_SIZE_ENV_VAR, "").strip().strip("'\"")
    if raw_value:
        try:
            val = int(raw_value)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_EMBEDDING_BATCH_SIZE


def resolve_embedding_model(model: str | None = None) -> str:
    """Resolve the embedding model from an explicit value, environment, or default."""
    resolved_model = model or os.getenv(EMBEDDING_MODEL_ENV_VAR) or DEFAULT_EMBEDDING_MODEL
    return resolved_model.strip().strip("'\"") or DEFAULT_EMBEDDING_MODEL


def create_embeddings(model: str | None = None) -> GoogleGenerativeAIEmbeddings:
    """Create Google Generative AI embeddings."""
    return GoogleGenerativeAIEmbeddings(model=resolve_embedding_model(model))


def _chunk_ids(chunks: list[Document]) -> list[str]:
    """A repeated paragraph at two positions must still have two distinct IDs."""
    return [
        hashlib.sha256(f"{position}\0{chunk.page_content}".encode("utf-8")).hexdigest()
        for position, chunk in enumerate(chunks)
    ]


def _discard_collection(client, name: str) -> None:
    try:
        client.delete_collection(name)
    except Exception:
        logging.getLogger(__name__).warning("Could not release an unused Chroma collection.")


def _add_chunks(
    store: Chroma, chunks: list[Document], ids: list[str], batch_size: int | None
) -> None:
    size = resolve_embedding_batch_size(batch_size)
    for start in range(0, len(chunks), size):
        store.add_documents(chunks[start : start + size], ids=ids[start : start + size])


def create_vector_store(
    chunks: list[Document],
    collection_name: str,
    persist_directory: str | Path | None = DEFAULT_PERSIST_DIRECTORY,
    embedding_model: str | None = None,
    batch_size: int | None = None,
) -> Chroma:
    """Populate a collection using stable IDs so retries cannot append duplicates."""
    if not chunks:
        raise ValueError("No chunks were provided for embedding.")

    ephemeral = persist_directory is None
    # Chroma's in-memory database is shared across Streamlit cache entries. An
    # evicted entry can still be in use by an active chat, so each owns its copy.
    name = f"lumina-web-{uuid.uuid4().hex}" if ephemeral else collection_name
    store = load_vector_store(name, persist_directory, embedding_model)
    if ephemeral:
        # Avoid a bound method here, which would keep the store itself alive.
        weakref.finalize(store, _discard_collection, store._client, name).atexit = False

    _add_chunks(store, chunks, _chunk_ids(chunks), batch_size)
    return store


def vector_store_document_count(vector_store: Chroma) -> int:
    """Return the number of stored vectors in a Chroma collection."""
    collection = getattr(vector_store, "_collection", None)
    if collection is not None and hasattr(collection, "count"):
        return int(collection.count())

    records = vector_store.get(include=[])
    return len(records.get("ids", []))


def load_vector_store(
    collection_name: str,
    persist_directory: str | Path | None = DEFAULT_PERSIST_DIRECTORY,
    embedding_model: str | None = None,
) -> Chroma:
    """Open or create a Chroma collection with cosine distance."""
    directory = str(ensure_directory(persist_directory)) if persist_directory is not None else None
    return Chroma(
        collection_name=collection_name,
        embedding_function=create_embeddings(embedding_model),
        persist_directory=directory,
        collection_metadata={"hnsw:space": "cosine"},
    )


def open_document_index(
    chunks: list[Document],
    collection_name: str,
    persist_directory: str | Path | None,
    embedding_model: str,
    batch_size: int | None = None,
    rebuild: bool = False,
) -> tuple[Chroma, bool]:
    """Open a verified index or publish a new generation after all batches succeed."""
    if not chunks:
        raise ValueError("No chunks were provided for embedding.")
    if persist_directory is None:
        return create_vector_store(chunks, collection_name, None, embedding_model, batch_size), False

    directory = ensure_directory(persist_directory)
    marker = directory / f"{collection_name}.current"
    try:
        generation = marker.read_text(encoding="ascii").strip()
    except (FileNotFoundError, UnicodeDecodeError):
        generation = ""

    ids = _chunk_ids(chunks)
    expected = set(ids)
    previous_name = None
    if re.fullmatch(r"[0-9a-f]{32}", generation):
        previous_name = f"{collection_name}-{generation}"
        if not rebuild:
            previous = load_vector_store(previous_name, directory, embedding_model)
            if set(previous.get(include=[])["ids"]) == expected:
                return previous, True

    generation = uuid.uuid4().hex
    name = f"{collection_name}-{generation}"
    pending = marker.with_suffix(f".{generation}.tmp")
    store = load_vector_store(name, directory, embedding_model)
    try:
        _add_chunks(store, chunks, ids, batch_size)
        if set(store.get(include=[])["ids"]) != expected:
            raise RuntimeError("The new index does not contain all expected chunks.")
        pending.write_text(generation, encoding="ascii")
        pending.replace(marker)
    except (Exception, KeyboardInterrupt):
        # A signal may arrive just after replace() committed the new generation.
        if not marker.exists() or marker.read_bytes().strip() != generation.encode("ascii"):
            _discard_collection(store._client, name)
        pending.unlink(missing_ok=True)
        raise

    if previous_name is not None:
        _discard_collection(store._client, previous_name)
    return store, False
