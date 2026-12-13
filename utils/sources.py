"""Source citation helpers for retrieved document chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document


@dataclass(frozen=True)
class SourceReference:
    """Display metadata for one deduplicated source."""

    number: int
    key: tuple[str, str, str]
    filename: str
    page: str
    section: str
    snippet: str
    relevance_score: float | None = None


def normalize_source_snippet(text: str, max_length: int) -> str:
    """Normalize and truncate source text for display."""
    snippet = " ".join(str(text).split())
    if max_length <= 0:
        return ""
    if len(snippet) > max_length:
        if max_length <= 3:
            return snippet[:max_length]
        snippet = f"{snippet[: max_length - 3].rstrip()}..."
    return snippet


def label_sources(documents: list[Document], filename: str) -> list[Document]:
    """Label citations for this request without mutating the shared documents."""
    return [
        document.model_copy(update={"metadata": {**document.metadata, "filename": filename}})
        for document in documents
    ]


def source_metadata(document: Document) -> tuple[str, str, str]:
    """Return stable source metadata from a retrieved document."""
    metadata = document.metadata or {}
    fallback_filename = Path(str(metadata.get("source") or "Document")).name
    filename = str(metadata.get("filename") or fallback_filename or "Document")
    page = str(metadata.get("page", "-"))
    section = str(metadata.get("section", "")).strip()
    return filename, page, section


def source_relevance_score(document: Document) -> float | None:
    """Return a normalized relevance score when retrieval provided one."""
    metadata = document.metadata or {}
    raw_score = metadata.get("relevance_score")
    if raw_score is None:
        return None
    try:
        return float(raw_score)
    except (TypeError, ValueError):
        return None


def build_source_references(
    documents: list[Document],
    max_sources: int | None = None,
    snippet_length: int = 280,
) -> list[SourceReference]:
    """Build numbered, deduplicated source references from retrieved documents."""
    references: list[SourceReference] = []
    seen: dict[tuple[str, str, str], int] = {}

    for document in documents:
        key = source_metadata(document)
        score = source_relevance_score(document)
        if key in seen:
            idx = seen[key]
            existing = references[idx]
            if score is not None and (existing.relevance_score is None or score > existing.relevance_score):
                references[idx] = SourceReference(
                    number=existing.number,
                    key=existing.key,
                    filename=existing.filename,
                    page=existing.page,
                    section=existing.section,
                    snippet=existing.snippet,
                    relevance_score=score,
                )
            continue

        filename, page, section = key
        seen[key] = len(references)
        references.append(
            SourceReference(
                number=len(references) + 1,
                key=key,
                filename=filename,
                page=page,
                section=section,
                snippet=normalize_source_snippet(document.page_content, snippet_length),
                relevance_score=score,
            )
        )
        if max_sources is not None and len(references) >= max_sources:
            break

    return references


def format_source_context(documents: list[Document]) -> str:
    """Format retrieved documents with numbered labels for cited QA prompts."""
    references = build_source_references(documents, snippet_length=0)
    source_numbers = {reference.key: reference.number for reference in references}
    blocks: list[str] = []

    for document in documents:
        filename, page, section = source_metadata(document)
        source_number = source_numbers[(filename, page, section)]
        label = f"Source [{source_number}]: page/section {page}"
        if section and section not in {page, f"Page {page}"}:
            label = f"{label} | {section}"
        blocks.append(f"{label}\n{document.page_content}")

    return "\n\n".join(blocks)


def format_source_lines(
    documents: list[Document],
    max_sources: int | None = None,
    snippet_length: int = 220,
) -> list[str]:
    """Format retrieved documents as readable citation lines."""
    sources: list[str] = []
    references = build_source_references(
        list(documents),
        max_sources=max_sources,
        snippet_length=snippet_length,
    )

    for reference in references:
        label_parts = [
            f"[{reference.number}] {reference.filename}",
            f"page/section {reference.page}",
        ]
        if reference.section and reference.section not in {
            reference.page,
            f"Page {reference.page}",
        }:
            label_parts.append(reference.section)
        if reference.relevance_score is not None:
            label_parts.append(f"relevance {reference.relevance_score:.2f}")

        label = " | ".join(label_parts)
        sources.append(f"{label} - {reference.snippet}" if reference.snippet else label)

    return sources
