"""Streamlit web UI for Lumina Doc."""

from __future__ import annotations

import hashlib
import re
import time
import tempfile
from dataclasses import dataclass
from html import escape
from pathlib import Path

import streamlit as st

from core.chatbot import (
    MAX_QUESTION_LENGTH,
    create_qa_chain,
    normalize_question,
    resolve_chat_model,
    stream_question,
    supports_temperature,
)
from core.embedder import create_vector_store, resolve_embedding_model
from core.loader import load_document
from core.splitter import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, split_documents
from utils.audit import (
    audit_event,
    audit_filename_fields,
    document_text_stats,
    duration_ms,
    estimate_token_count,
)
from utils.helpers import (
    DEFAULT_MAX_CHUNKS,
    DEFAULT_MAX_FILE_SIZE_MB,
    DEFAULT_MAX_PAGES,
    DocumentLimitError,
    document_collection_name,
    load_environment,
    validate_document_limits,
    validate_file_size,
)
from utils.security import (
    ALLOWED_CHAT_MODELS_ENV_VAR,
    ALLOWED_EMBEDDING_MODELS_ENV_VAR,
    DEFAULT_MAX_AUTH_ATTEMPTS_PER_MINUTE,
    DEFAULT_MAX_GLOBAL_AUTH_ATTEMPTS_PER_MINUTE,
    DEFAULT_MAX_QUESTIONS_PER_MINUTE,
    DEFAULT_MAX_GLOBAL_QUESTIONS_PER_MINUTE,
    MAX_AUTH_ATTEMPTS_PER_MINUTE_ENV_VAR,
    MAX_GLOBAL_AUTH_ATTEMPTS_PER_MINUTE_ENV_VAR,
    MAX_GLOBAL_QUESTIONS_PER_MINUTE_ENV_VAR,
    MAX_QUESTIONS_PER_MINUTE_ENV_VAR,
    RATE_LIMIT_WINDOW_SECONDS,
    active_rate_limit_timestamps,
    check_global_auth_rate_limit,
    check_global_index_rate_limit,
    check_global_rate_limit,
    check_rate_limit,
    configured_model_options,
    configured_password,
    int_from_env,
    verify_password,
)
from utils.sources import (
    build_source_references,
    format_source_lines,
    label_sources,
    normalize_source_snippet,
)


APP_TITLE = "Lumina Doc — Chatbot Dokumen Cerdas"
SOURCE_SNIPPET_LENGTH = 280
DEFAULT_RETRIEVAL_K = 4
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MIN_RELEVANCE_SCORE = 0.0
PROCESSING_STEPS: tuple[tuple[int, str], ...] = (
    (10, "Menyimpan file sementara..."),
    (30, "Membaca isi dokumen..."),
    (55, "Memecah teks menjadi chunk..."),
    (80, "Membuat embedding dan indeks pencarian..."),
    (95, "Menyiapkan sesi tanya jawab..."),
)
USER_SAFE_ERROR_MESSAGES = {
    "document_processing": (
        "Gagal memproses dokumen. Periksa format, ukuran, lalu coba lagi."
    ),
    "question_answering": (
        "Gagal menjawab pertanyaan. Coba lagi dalam beberapa saat."
    ),
}


@dataclass(frozen=True)
class AppSettings:
    chunk_size: int
    chunk_overlap: int
    retrieval_k: int
    min_relevance_score: float
    chat_model: str
    embedding_model: str
    temperature: float
    max_file_size_mb: int
    max_pages: int
    max_chunks: int

    def answer_settings(self) -> dict:
        return {
            "retrieval_k": self.retrieval_k,
            "min_relevance_score": self.min_relevance_score,
            "chat_model": self.chat_model,
            "temperature": self.temperature,
        }


def configure_page() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
            .main .block-container {
                padding-top: 2rem;
                max-width: 1240px;
            }
            [data-testid="stSidebar"] {
                background: #f7f9fb;
            }
            .lumina-meta {
                border: 1px solid #e6eaf0;
                border-radius: 8px;
                padding: 0.85rem 1rem;
                background: #ffffff;
                margin-bottom: 0.75rem;
            }
            .lumina-source {
                color: #52616f;
                font-size: 0.88rem;
                line-height: 1.45;
                border-left: 3px solid #2f80ed;
                padding: 0.65rem 0 0.65rem 0.75rem;
                margin-bottom: 0.7rem;
                background: #f8fbff;
            }
            .lumina-source-title {
                color: #17212b;
                font-weight: 700;
                margin-bottom: 0.2rem;
            }
            .lumina-source-snippet {
                margin-top: 0.45rem;
            }

            :root {
                --lumina-ink: #171914;
                --lumina-muted: #73776d;
                --lumina-paper: #f5f4ef;
                --lumina-white: #fffef9;
                --lumina-line: #dedfd6;
                --lumina-lime: #d8f36a;
                --lumina-lime-deep: #9aae36;
                --lumina-sidebar: #1b1d19;
            }

            html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
            .stApp { background: var(--lumina-paper); color: var(--lumina-ink); }
            [data-testid="stHeader"] { background: transparent; }
            [data-testid="stToolbar"] { opacity: 0.55; }
            .main .block-container { padding: 3.25rem 4rem 7rem; max-width: 1240px; }

            [data-testid="stSidebar"] {
                background: var(--lumina-sidebar);
                border-right: 1px solid #30332d;
            }

            [data-testid="stSidebar"] > div:first-child {
                background: var(--lumina-sidebar);
                padding: 1.4rem 1.15rem 2rem;
            }

            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
                color: #c9cec1;
            }

            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
                background: #242720;
                border: 1px dashed #59604f;
                border-radius: 14px;
                padding: 1rem 0.9rem;
            }

            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small { color: #899080; }
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div:last-child { color: #899080 !important; }
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div:last-child span { color: #899080 !important; }
    
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
                color: var(--lumina-ink);
                background: var(--lumina-lime);
                border: 0;
                border-radius: 999px;
                font-weight: 800;
            }

            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button p { color: var(--lumina-ink) !important; }

            [data-testid="stSidebar"] [data-testid="stExpander"] {
                background: #22251f;
                border: 1px solid #363b31;
                border-radius: 13px;
            }

            [data-testid="stSidebar"] [data-testid="stExpander"] summary p {
                color: #f2f4e9;
                font-weight: 700;
            }

            [data-testid="stSidebar"] input,
            [data-testid="stSidebar"] [data-baseweb="select"] > div {
                background: #2a2d26;
                color: #f2f4e9;
                border-color: #4a5142;
            }

            [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {
                background: #2a2d26;
                border: 1px solid #4a5142;
                border-radius: 10px;
                overflow: hidden;
            }

            [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button {
                background: #34392f;
                border-left: 1px solid #4a5142;
                color: #e9efdd;
            }

            [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button:hover {
                background: var(--lumina-lime);
                color: var(--lumina-ink);
            }

            [data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
                background: var(--lumina-lime);
            }

            [data-testid="stSidebar"] [data-baseweb="slider"] div[style*="height: 0.25rem"] {
                background-color: #59604f !important;
                background-image: none !important;
            }

            [data-testid="stSidebar"] [data-testid="stButton"] button {
                background: transparent;
                color: #b9c0b0;
                border: 1px solid #42483b;
                border-radius: 999px;
            }

            [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
                border-color: var(--lumina-lime);
                color: var(--lumina-lime);
            }

            [data-testid="stSidebar"] [data-testid="stStatusWidget"] {
                background: #242720;
                border: 1px solid #363b31;
                border-radius: 13px;
            }

            [data-testid="stSidebar"] [data-testid="stProgressBar"] > div > div {
                background: var(--lumina-lime);
            }

            [data-testid="stSidebar"] [data-testid="stProgressBar"] label,
            [data-testid="stSidebar"] [data-testid="stStatusWidget"] p {
                color: #c9cec1;
            }

            [data-testid="stAlert"] {
                border-radius: 12px;
                box-shadow: none;
            }

            .stButton > button {
                background: var(--lumina-ink);
                color: #f7f8ef;
                border-radius: 999px;
                font-weight: 700;
            }

            [data-testid="stChatInput"] button {
                background: var(--lumina-lime);
                border-radius: 9px;
                color: var(--lumina-ink);
            }

            [data-testid="stChatInput"] button:hover { background: #c9e65a; }

            [data-testid="stExpander"] details summary p {
                font-size: 0.78rem;
                letter-spacing: 0.01em;
            }

            .lumina-auth-header { align-items: center; display: flex; gap: 0.7rem; margin: 4.5rem auto 2.4rem; max-width: 520px; }
            .lumina-auth-header .lumina-brand-mark { flex: 0 0 auto; }
            .lumina-auth-name { color: var(--lumina-ink); font-size: 1rem; font-weight: 800; letter-spacing: -0.03em; }
            .lumina-auth-note { color: var(--lumina-muted); font-family: 'DM Mono', monospace; font-size: 0.64rem; letter-spacing: 0.08em; text-transform: uppercase; }
            .lumina-auth-kicker { color: var(--lumina-lime-deep); font-family: 'DM Mono', monospace; font-size: 0.68rem; letter-spacing: 0.14em; margin: 0 auto 0.8rem; max-width: 520px; text-transform: uppercase; }
            .lumina-auth-title { color: var(--lumina-ink); font-size: clamp(2.4rem, 5vw, 4.1rem); font-weight: 800; letter-spacing: -0.075em; line-height: 0.98; margin: 0 auto; max-width: 520px; }
            .lumina-auth-copy { color: var(--lumina-muted); font-size: 0.9rem; line-height: 1.65; margin: 1rem auto 2rem; max-width: 520px; }
            [data-testid="stTextInput"] { margin: 0 auto; max-width: 520px; }
            [data-testid="stTextInput"] input { background: var(--lumina-white); border: 1px solid #c8cabf; border-radius: 12px; }
            .lumina-auth-action { margin: 0 auto; max-width: 520px; }
            .lumina-auth-action + div [data-testid="stButton"] button { background: var(--lumina-ink); color: #f7f8ef; width: 100%; }

            .lumina-sidebar-brand {
                display: flex;
                align-items: center;
                gap: 0.7rem;
                padding: 0.3rem 0.25rem 2.25rem;
            }

            .lumina-brand-mark {
                display: grid;
                place-items: center;
                width: 2.2rem;
                height: 2.2rem;
                border-radius: 9px;
                background: var(--lumina-lime);
                color: var(--lumina-ink);
                font-size: 1.2rem;
                font-weight: 800;
                transform: rotate(-5deg);
            }

            .lumina-brand-name { color: #f4f7eb; font-size: 1rem; font-weight: 800; letter-spacing: -0.03em; }
            .lumina-brand-note { color: #899080; font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; }
            .lumina-sidebar-kicker { color: #737d6c; font-family: 'DM Mono', monospace; font-size: 0.65rem; letter-spacing: 0.12em; margin: 0.4rem 0 0.55rem; text-transform: uppercase; }

            .lumina-main-header {
                display: flex;
                align-items: flex-start;
                justify-content: space-between;
                gap: 2rem;
                margin: 0 auto 2.6rem;
                max-width: 930px;
            }

            .lumina-eyebrow { color: var(--lumina-lime-deep); font-family: 'DM Mono', monospace; font-size: 0.68rem; letter-spacing: 0.14em; margin-bottom: 0.8rem; text-transform: uppercase; }
            .lumina-main-header h1 { color: var(--lumina-ink); font-size: clamp(2.4rem, 4.4vw, 4.3rem); font-weight: 800; letter-spacing: -0.075em; line-height: 0.98; margin: 0; max-width: 680px; }
            .lumina-header-copy { color: var(--lumina-muted); font-size: 0.93rem; line-height: 1.65; margin: 1.15rem 0 0; max-width: 480px; }
            .lumina-header-index { border-top: 1px solid var(--lumina-line); color: var(--lumina-muted); font-family: 'DM Mono', monospace; font-size: 0.68rem; line-height: 1.5; min-width: 155px; padding-top: 0.65rem; text-align: right; }
            .lumina-header-index strong { color: var(--lumina-ink); display: block; font-family: 'Manrope', sans-serif; font-size: 0.78rem; margin-bottom: 0.18rem; }

            .lumina-empty {
                background: var(--lumina-white);
                border: 1px solid var(--lumina-line);
                border-radius: 22px;
                margin: 0 auto;
                max-width: 930px;
                overflow: hidden;
            }

            .lumina-empty-top {
                align-items: flex-end;
                background: var(--lumina-ink);
                color: #f7f8ef;
                display: flex;
                justify-content: space-between;
                min-height: 185px;
                padding: 2rem 2.15rem;
            }

            .lumina-empty-top h2 { font-size: 1.9rem; letter-spacing: -0.055em; line-height: 1.02; margin: 0; max-width: 370px; }
            .lumina-empty-number { color: var(--lumina-lime); font-family: 'DM Mono', monospace; font-size: 3.3rem; letter-spacing: -0.1em; line-height: 0.8; }
            .lumina-empty-body { color: var(--lumina-muted); font-size: 0.9rem; line-height: 1.65; padding: 1.5rem 2.15rem 1.8rem; }
            .lumina-empty-body p { margin: 0 0 1.35rem; max-width: 560px; }

            .lumina-feature-grid { border-top: 1px solid var(--lumina-line); display: grid; grid-template-columns: repeat(3, 1fr); }
            .lumina-feature { border-right: 1px solid var(--lumina-line); padding: 1.05rem 1.2rem 1.2rem; }
            .lumina-feature:last-child { border-right: 0; }
            .lumina-feature-index { color: var(--lumina-lime-deep); font-family: 'DM Mono', monospace; font-size: 0.65rem; }
            .lumina-feature strong { color: var(--lumina-ink); display: block; font-size: 0.82rem; margin: 0.55rem 0 0.25rem; }
            .lumina-feature span { color: var(--lumina-muted); display: block; font-size: 0.72rem; line-height: 1.45; }

            .lumina-document-strip {
                align-items: center;
                background: var(--lumina-white);
                border: 1px solid var(--lumina-line);
                border-radius: 14px;
                display: flex;
                justify-content: space-between;
                margin: 0 auto 1.4rem;
                max-width: 930px;
                padding: 0.85rem 1.1rem;
            }

            .lumina-document-name { color: var(--lumina-ink); font-size: 0.84rem; font-weight: 800; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
            .lumina-document-meta { color: var(--lumina-muted); font-family: 'DM Mono', monospace; font-size: 0.67rem; white-space: nowrap; }
            .lumina-status-pill { background: #eef7c9; border: 1px solid #d2e894; border-radius: 999px; color: #5e741d; font-family: 'DM Mono', monospace; font-size: 0.63rem; margin-left: 0.8rem; padding: 0.3rem 0.55rem; white-space: nowrap; }

            .lumina-meta {
                background: #242720;
                border: 1px solid #363b31;
                border-radius: 13px;
                color: #aeb7a4;
                font-size: 0.76rem;
                line-height: 1.5;
                margin-bottom: 0.75rem;
                padding: 0.9rem 1rem;
            }

            .lumina-meta strong { color: #eef2e6; font-size: 0.67rem; letter-spacing: 0.04em; text-transform: uppercase; }
            .lumina-meta-file { border-bottom: 1px solid #3b4136; display: flex; flex-direction: column; gap: 0.2rem; padding-bottom: 0.8rem; }
            .lumina-meta-file span { color: #8e9888; font-family: 'DM Mono', monospace; font-size: 0.68rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
            .lumina-meta-grid { display: grid; gap: 0.8rem 0.65rem; grid-template-columns: repeat(2, 1fr); padding: 0.85rem 0; }
            .lumina-meta-grid span { color: #7f8979; display: block; font-family: 'DM Mono', monospace; font-size: 0.61rem; line-height: 1.25; text-transform: uppercase; }
            .lumina-meta-grid strong { color: #eef2e6; display: block; font-size: 0.83rem; margin-top: 0.2rem; }
            .lumina-meta-footer { border-top: 1px solid #3b4136; color: #8e9888; font-family: 'DM Mono', monospace; font-size: 0.62rem; line-height: 1.45; padding-top: 0.75rem; word-break: break-word; }
            .lumina-ready { color: var(--lumina-lime); font-family: 'DM Mono', monospace; font-size: 0.68rem; letter-spacing: 0.04em; margin: 0.6rem 0 0.9rem; }
            .lumina-ready span { color: #8ca835; font-size: 0.9rem; margin-right: 0.25rem; }
            .lumina-caption { color: var(--lumina-muted); font-size: 0.74rem; line-height: 1.5; margin: 0 0 0.7rem; }

            [data-testid="stChatMessage"] { border-top: 1px solid var(--lumina-line); margin: 0 auto; max-width: 930px; padding: 1.45rem 0; }
            [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { color: var(--lumina-ink); font-size: 0.92rem; line-height: 1.72; }
            [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) { background: rgba(255, 254, 249, 0.55); }
            [data-testid="stChatMessageAvatarUser"] { background: var(--lumina-lime); border-radius: 9px; color: var(--lumina-ink); }
            [data-testid="stChatMessageAvatarAssistant"] { background: var(--lumina-ink); border-radius: 9px; color: var(--lumina-lime); }
            [data-testid="stChatInput"] { margin: 1rem auto 0; max-width: 930px; }
            [data-testid="stChatInput"] textarea { background: var(--lumina-white); border: 1px solid #c8cabf; border-radius: 14px; color: var(--lumina-ink); font-size: 0.88rem; }
            [data-testid="stChatInput"] textarea:focus { border-color: var(--lumina-lime-deep); box-shadow: 0 0 0 3px rgba(216, 243, 106, 0.28); }
            [data-testid="stExpander"] { border-color: var(--lumina-line); border-radius: 12px; }

            @media (max-width: 800px) {
                .main .block-container { padding: 2.2rem 1.15rem 5rem; }
                .lumina-main-header { display: block; margin-bottom: 1.8rem; }
                .lumina-header-index { margin-top: 1.5rem; text-align: left; }
                .lumina-empty-top { min-height: 150px; padding: 1.4rem; }
                .lumina-empty-body { padding: 1.35rem 1.4rem 1.5rem; }
                .lumina-feature-grid { grid-template-columns: 1fr; }
                .lumina-feature { border-bottom: 1px solid var(--lumina-line); border-right: 0; }
                .lumina-feature:last-child { border-bottom: 0; }
                .lumina-document-strip { align-items: flex-start; flex-direction: column; gap: 0.55rem; }
                .lumina-status-pill { margin-left: 0.35rem; }
            }

            @media (max-width: 520px) {
                .main .block-container { padding: 1.5rem 0.85rem 4rem; }
                .lumina-main-header h1 { font-size: clamp(2.15rem, 10vw, 3.1rem); letter-spacing: -0.07em; }
                .lumina-header-copy { font-size: 0.84rem; }
                .lumina-header-index { font-size: 0.62rem; min-width: 0; }
                .lumina-document-name { max-width: 260px; }
                .lumina-empty-top { gap: 0.7rem; min-height: 0; padding: 1.25rem; }
                .lumina-empty-top h2 { font-size: 1.55rem; }
                .lumina-empty-number { font-size: 2.5rem; }
                .lumina-empty-body { font-size: 0.82rem; padding: 1.2rem 1.25rem 1.4rem; }
                .lumina-feature { padding: 0.9rem 1rem 1rem; }
                .lumina-document-meta { font-size: 0.61rem; }
            }

            :focus-visible { outline: 3px solid rgba(154, 174, 54, 0.55); outline-offset: 2px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def user_safe_error_message(operation: str) -> str:
    """Return a generic message that does not expose internal exception details."""
    return USER_SAFE_ERROR_MESSAGES.get(
        operation,
        "Terjadi kesalahan. Coba lagi dalam beberapa saat.",
    )


def classify_user_error(exc: Exception, operation: str) -> str:
    """Return safe, user-friendly error guidance without leaking sensitive tracebacks."""
    if isinstance(exc, DocumentLimitError):
        return str(exc)
    msg = str(exc).lower()
    if any(k in msg for k in ["api_key", "invalid api key", "unauthorized", "401"]):
        return "Kunci API Google Gemini tidak valid atau belum diatur. Periksa konfigurasi GOOGLE_API_KEY."
    if any(k in msg for k in ["resource_exhausted", "quota", "429", "rate limit"]):
        return "Batas kuota atau rate limit Google Gemini tercapai. Tunggu beberapa saat sebelum mencoba lagi."
    if any(k in msg for k in ["safety", "blocked", "harm_category"]):
        return "Pertanyaan atau respons diblokir oleh kebijakan keamanan konten Google Gemini."
    if any(k in msg for k in ["not found", "404", "is not found for api version"]):
        return "Model AI atau endpoint tidak ditemukan. Periksa konfigurasi nama model di pengaturan."
    return user_safe_error_message(operation)


def initialize_state() -> None:
    defaults = {
        "authenticated": False,
        "auth_timestamp": 0.0,
        "messages": [],
        "qa_chain": None,
        "document_meta": None,
        "processed_file_id": None,
        "auth_attempt_timestamps": [],
        "question_timestamps": [],
        "index_timestamps": [],
        "uploader_key": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_document_state() -> None:
    st.session_state.messages = []
    st.session_state.qa_chain = None
    st.session_state.document_meta = None
    st.session_state.processed_file_id = None


def save_uploaded_file(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return Path(temp_file.name)


def uploaded_file_hash(uploaded_file) -> str:
    return hashlib.sha256(uploaded_file.getbuffer()).hexdigest()


def document_embedding_cache_key(
    file_hash: str,
    settings: AppSettings,
    file_type: str = "",
) -> tuple[str, str]:
    """Share only equivalent parsed content, independently of the upload name."""
    name = document_collection_name(
        "uploaded",
        file_hash,
        settings.chunk_size,
        settings.chunk_overlap,
        settings.embedding_model,
        file_type=file_type,
    )
    return name, settings.embedding_model


@st.cache_resource(show_spinner=False, max_entries=10)
def get_cached_vector_store(collection_name: str, embedding_model: str, _chunks: tuple):
    """Keep user-specific names and paths out of the shared collection."""
    chunks = []
    for chunk in _chunks:
        metadata = chunk.metadata.copy()
        metadata.pop("filename", None)
        metadata.pop("source", None)
        chunks.append(chunk.model_copy(update={"metadata": metadata}))
    return create_vector_store(
        chunks,
        collection_name=collection_name,
        persist_directory=None,
        embedding_model=embedding_model or None,
    )


def configure_chat(vector_store, settings: AppSettings) -> None:
    st.session_state.qa_chain = create_qa_chain(
        vector_store,
        k=settings.retrieval_k,
        model=settings.chat_model or None,
        temperature=settings.temperature,
        min_relevance_score=settings.min_relevance_score or None,
    )
    st.session_state.document_meta.update(settings.answer_settings())


def reserve_index_slot() -> None:
    """Charge new indexing attempts, never chat reruns or retrieval-only changes."""
    now = time.time()
    allowed, timestamps, retry = check_rate_limit(
        st.session_state.index_timestamps, now, int_from_env("LUMINA_MAX_INDEXES_PER_MINUTE", 5)
    )
    if allowed:
        allowed, retry = check_global_index_rate_limit(
            now, int_from_env("LUMINA_MAX_GLOBAL_INDEXES_PER_MINUTE", 30)
        )
    if not allowed:
        audit_event("index_rate_limited", retry_after_seconds=retry)
        raise DocumentLimitError(f"Terlalu banyak pemrosesan dokumen. Coba lagi dalam {retry} detik.")
    st.session_state.index_timestamps = timestamps


def _web_limit(selected: int, maximum: int) -> int:
    return min(selected, maximum) if selected > 0 else maximum


def render_processing_step(status, progress, step_index: int) -> None:
    percent, label = PROCESSING_STEPS[step_index]
    status.write(label)
    progress.progress(percent, text=label)


def process_uploaded_document(uploaded_file, settings: AppSettings) -> None:
    processing_started_at = time.perf_counter()
    file_size_attr = getattr(uploaded_file, "size", None)
    file_size = int(
        file_size_attr if file_size_attr is not None else len(uploaded_file.getbuffer())
    )
    validate_file_size(file_size, _web_limit(settings.max_file_size_mb, DEFAULT_MAX_FILE_SIZE_MB))
    max_pages = _web_limit(settings.max_pages, DEFAULT_MAX_PAGES)
    max_chunks = _web_limit(settings.max_chunks, DEFAULT_MAX_CHUNKS)
    key = document_embedding_cache_key(
        uploaded_file_hash(uploaded_file), settings, Path(uploaded_file.name).suffix
    )
    file_id = (uploaded_file.name, key)
    if st.session_state.processed_file_id == file_id:
        meta = st.session_state.document_meta
        validate_document_limits(meta["total_pages"], meta["total_chunks"], max_pages, max_chunks)
        if any(meta.get(k) != v for k, v in settings.answer_settings().items()):
            configure_chat(st.session_state.qa_chain.vector_store, settings)
        return

    reserve_index_slot()
    temp_path: Path | None = None
    with st.status("Memproses dokumen...", expanded=True) as status:
        progress = st.progress(0, text="Menyiapkan dokumen...")
        try:
            render_processing_step(status, progress, 0)
            temp_path = save_uploaded_file(uploaded_file)

            render_processing_step(status, progress, 1)
            loaded = load_document(temp_path, max_pages=max_pages)

            render_processing_step(status, progress, 2)
            chunks = split_documents(
                loaded.documents,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                max_chunks=max_chunks,
            )
            chunk_stats = document_text_stats(chunks)
            render_processing_step(status, progress, 3)
            vector_store = get_cached_vector_store(*key, tuple(chunks))

            render_processing_step(status, progress, 4)
            st.session_state.document_meta = {
                "filename": uploaded_file.name,
                "file_type": loaded.file_type,
                "total_pages": loaded.total_pages,
                "total_chunks": len(chunks),
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "embedding_model": settings.embedding_model,
            }
            configure_chat(vector_store, settings)
            audit_event(
                "document_processed",
                **audit_filename_fields(uploaded_file.name),
                file_type=loaded.file_type,
                total_pages=loaded.total_pages,
                total_chunks=len(chunks),
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                retrieval_k=settings.retrieval_k,
                min_relevance_score=settings.min_relevance_score,
                processing_duration_ms=duration_ms(processing_started_at),
                indexed_text_chars=chunk_stats["text_chars"],
                estimated_indexed_tokens=chunk_stats["estimated_tokens"],
            )
            st.session_state.processed_file_id = file_id
            st.session_state.messages = []
            progress.progress(100, text="Dokumen siap ditanyakan.")
            status.update(label="Dokumen selesai diproses.", state="complete", expanded=False)
        except Exception as exc:
            audit_event(
                "document_processing_error",
                **audit_filename_fields(uploaded_file.name),
                error_type=type(exc).__name__,
                processing_duration_ms=duration_ms(processing_started_at),
            )
            status.update(label="Pemrosesan dokumen gagal.", state="error", expanded=True)
            raise
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def render_settings_controls() -> AppSettings:
    with st.expander("Tuning indeks", expanded=False):
        st.markdown(
            '<div class="lumina-caption">Atur seberapa luas Lumina membaca konteks sebelum menjawab.</div>',
            unsafe_allow_html=True,
        )
        chunk_size = int(
            st.number_input(
                "Ukuran chunk",
                min_value=100,
                max_value=8000,
                value=DEFAULT_CHUNK_SIZE,
                step=100,
            )
        )
        chunk_overlap = int(
            st.number_input(
                "Overlap chunk",
                min_value=0,
                max_value=max(0, chunk_size - 1),
                value=min(DEFAULT_CHUNK_OVERLAP, max(0, chunk_size - 1)),
                step=50,
            )
        )
        retrieval_k = int(
            st.number_input(
                "Top-k sumber",
                min_value=1,
                max_value=20,
                value=DEFAULT_RETRIEVAL_K,
                step=1,
            )
        )
        min_relevance_score = float(
            st.slider(
                "Minimum relevansi",
                min_value=0.0,
                max_value=1.0,
                value=DEFAULT_MIN_RELEVANCE_SCORE,
                step=0.05,
            )
        )
        chat_model_default = resolve_chat_model()
        chat_options = configured_model_options(
            ALLOWED_CHAT_MODELS_ENV_VAR,
            chat_model_default,
        )
        chat_index = (
            chat_options.index(chat_model_default)
            if chat_model_default in chat_options
            else 0
        )
        chat_model = st.selectbox(
            "Model chat",
            options=chat_options,
            index=chat_index,
        ).strip()
        adjustable = supports_temperature(chat_model)
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_TEMPERATURE,
            step=0.05,
            disabled=not adjustable,
            help=None if adjustable else "Model ini mengatur temperature secara otomatis.",
        )
        embedding_model_default = resolve_embedding_model()
        embed_options = configured_model_options(
            ALLOWED_EMBEDDING_MODELS_ENV_VAR,
            embedding_model_default,
        )
        embed_index = (
            embed_options.index(embedding_model_default)
            if embedding_model_default in embed_options
            else 0
        )
        embedding_model = st.selectbox(
            "Model embedding",
            options=embed_options,
            index=embed_index,
        ).strip()
        max_file_size_mb = int(
            st.number_input(
                "Batas file (MB)",
                min_value=1,
                max_value=DEFAULT_MAX_FILE_SIZE_MB,
                value=DEFAULT_MAX_FILE_SIZE_MB,
                step=5,
            )
        )
        max_pages = int(
            st.number_input(
                "Batas halaman/bagian",
                min_value=1,
                max_value=DEFAULT_MAX_PAGES,
                value=DEFAULT_MAX_PAGES,
                step=50,
            )
        )
        max_chunks = int(
            st.number_input(
                "Batas chunk",
                min_value=1,
                max_value=DEFAULT_MAX_CHUNKS,
                value=DEFAULT_MAX_CHUNKS,
                step=100,
            )
        )

    return AppSettings(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_k=retrieval_k,
        min_relevance_score=min_relevance_score,
        chat_model=chat_model,
        embedding_model=embedding_model,
        temperature=temperature,
        max_file_size_mb=max_file_size_mb,
        max_pages=max_pages,
        max_chunks=max_chunks,
    )


def authenticate_session() -> bool:
    expected_password = configured_password()
    if not expected_password:
        return True

    session_lifetime_minutes = int_from_env(
        "LUMINA_SESSION_LIFETIME_MINUTES",
        120,
    )
    now = time.time()
    if st.session_state.authenticated:
        elapsed = now - st.session_state.get("auth_timestamp", now)
        if session_lifetime_minutes <= 0 or elapsed < session_lifetime_minutes * 60:
            return True
        st.session_state.authenticated = False
        st.session_state.auth_timestamp = 0.0
        reset_document_state()
        st.session_state.uploader_key += 1
        st.warning("Sesi telah kedaluwarsa. Silakan masuk kembali dan unggah ulang dokumen.")

    st.markdown(
        """
        <div class="lumina-auth-header">
            <div class="lumina-brand-mark">L</div>
            <div><div class="lumina-auth-name">Lumina Doc</div><div class="lumina-auth-note">private document intelligence</div></div>
        </div>
        <div class="lumina-auth-kicker">Restricted workspace / access required</div>
        <h1 class="lumina-auth-title">Buka ruang<br>kerjamu.</h1>
        <p class="lumina-auth-copy">Masukkan kode akses untuk mulai membaca dokumen.</p>
        """,
        unsafe_allow_html=True,
    )
    with st.form("lumina_auth_form", border=False):
        password = st.text_input("Access code", type="password")
        submitted = st.form_submit_button("Buka ruang kerja", width="stretch")
    if submitted:
        now = time.time()
        allowed, timestamps, retry_after = evaluate_auth_attempt_limit(
            list(st.session_state.auth_attempt_timestamps),
            now,
            int_from_env(
                MAX_AUTH_ATTEMPTS_PER_MINUTE_ENV_VAR,
                DEFAULT_MAX_AUTH_ATTEMPTS_PER_MINUTE,
            ),
        )
        st.session_state.auth_attempt_timestamps = timestamps
        if not allowed:
            audit_event("auth_rate_limited", retry_after_seconds=retry_after)
            st.warning(
                f"Terlalu banyak percobaan masuk. Coba lagi dalam {retry_after} detik."
            )
            return False

        global_allowed, global_retry_after = check_global_auth_rate_limit(
            now,
            int_from_env(
                MAX_GLOBAL_AUTH_ATTEMPTS_PER_MINUTE_ENV_VAR,
                DEFAULT_MAX_GLOBAL_AUTH_ATTEMPTS_PER_MINUTE,
            ),
            RATE_LIMIT_WINDOW_SECONDS,
        )
        if not global_allowed:
            audit_event(
                "auth_global_rate_limited",
                retry_after_seconds=global_retry_after,
            )
            st.warning(
                f"Layanan sedang sibuk. Coba lagi dalam {global_retry_after} detik."
            )
            return False

        if not verify_password(password, expected_password):
            audit_event("auth_failure")
            st.error("Password tidak cocok.")
            return False

        st.session_state.authenticated = True
        st.session_state.auth_timestamp = now
        st.session_state.auth_attempt_timestamps = []
        audit_event("auth_success")
        st.rerun()
    return False


def evaluate_auth_attempt_limit(
    attempt_timestamps: list[float],
    now: float,
    max_attempts: int,
) -> tuple[bool, list[float], int]:
    """Check password-attempt rate limits without reaching into Streamlit state."""
    return check_rate_limit(
        attempt_timestamps,
        now,
        max_attempts,
        RATE_LIMIT_WINDOW_SECONDS,
    )


def evaluate_question_rate_limit(
    session_timestamps: list[float],
    now: float,
    max_questions: int,
    max_global_questions: int,
) -> tuple[bool, list[float], int, str | None]:
    """Check question limits while avoiding session quota use on global blocks."""
    session_allowed, session_candidate, session_retry_after = check_rate_limit(
        session_timestamps,
        now,
        max_questions,
        RATE_LIMIT_WINDOW_SECONDS,
    )
    if not session_allowed:
        return False, session_candidate, session_retry_after, "session"

    global_allowed, global_retry_after = check_global_rate_limit(
        now,
        max_global_questions,
        RATE_LIMIT_WINDOW_SECONDS,
    )
    if not global_allowed:
        active_session_timestamps = active_rate_limit_timestamps(
            session_timestamps,
            now,
            RATE_LIMIT_WINDOW_SECONDS,
        )
        return False, active_session_timestamps, global_retry_after, "global"

    return True, session_candidate, 0, None


def rate_limit_question() -> bool:
    now = time.time()
    max_questions = int_from_env(
        MAX_QUESTIONS_PER_MINUTE_ENV_VAR,
        DEFAULT_MAX_QUESTIONS_PER_MINUTE,
    )
    max_global_questions = int_from_env(
        MAX_GLOBAL_QUESTIONS_PER_MINUTE_ENV_VAR,
        DEFAULT_MAX_GLOBAL_QUESTIONS_PER_MINUTE,
    )
    allowed, timestamps, retry_after, limit_scope = evaluate_question_rate_limit(
        list(st.session_state.question_timestamps),
        now,
        max_questions,
        max_global_questions,
    )
    st.session_state.question_timestamps = timestamps
    if allowed:
        return True

    if limit_scope == "session":
        audit_event("question_rate_limited", retry_after_seconds=retry_after)
        st.warning(f"Terlalu banyak pertanyaan. Coba lagi dalam {retry_after} detik.")
        return False

    audit_event(
        "question_global_rate_limited",
        retry_after_seconds=retry_after,
    )
    st.warning(
        f"Layanan sedang sibuk. Coba lagi dalam {retry_after} detik."
    )
    return False


def export_chat_markdown(messages: list[dict], doc_name: str) -> str:
    lines = [
        "# Riwayat Tanya Jawab Lumina Doc",
        f"**Dokumen:** {doc_name}",
        "",
    ]
    for msg in messages:
        role = "Pengguna" if msg["role"] == "user" else "Lumina Doc"
        lines.append(f"### {role}:")
        lines.append(str(msg["content"]))
        if msg.get("source_lines"):
            lines.append("")
            lines.append("**Sumber Rujukan:**")
            for src in msg["source_lines"]:
                lines.append(f"- {src}")
        lines.append("")
    return "\n".join(lines)


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="lumina-sidebar-brand">
                <div class="lumina-brand-mark">L</div>
                <div>
                    <div class="lumina-brand-name">Lumina Doc</div>
                    <div class="lumina-brand-note">document intelligence</div>
                </div>
            </div>
            <div class="lumina-sidebar-kicker">01 / Workspace</div>
            """,
            unsafe_allow_html=True,
        )
        settings = render_settings_controls()
        st.markdown('<div class="lumina-sidebar-kicker">03 / Add source</div>', unsafe_allow_html=True)
        st.caption(
            "Saat membuat indeks, semua potongan teks dikirim ke Google untuk membuat embedding. "
            "Saat menjawab, Gemini menerima pertanyaan, riwayat terbaru, dan kutipan yang relevan."
        )
        uploaded_file = st.file_uploader(
            "Tambah dokumen",
            type=["pdf", "docx", "epub", "txt", "md"],
            accept_multiple_files=False,
            key=f"doc_uploader_{st.session_state.get('uploader_key', 0)}",
        )

        if uploaded_file is not None:
            try:
                process_uploaded_document(uploaded_file, settings)
                st.markdown(
                    '<div class="lumina-ready"><span>●</span> DOCUMENT READY FOR QUESTIONS</div>',
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                reset_document_state()
                st.session_state.uploader_key = st.session_state.get("uploader_key", 0) + 1
                st.error(classify_user_error(exc, "document_processing"))
        elif st.session_state.document_meta is not None:
            reset_document_state()

        meta = st.session_state.document_meta
        if meta:
            chunk_size = meta.get("chunk_size", DEFAULT_CHUNK_SIZE)
            chunk_overlap = meta.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP)
            retrieval_k = meta.get("retrieval_k", DEFAULT_RETRIEVAL_K)
            min_relevance_score = float(
                meta.get("min_relevance_score", DEFAULT_MIN_RELEVANCE_SCORE)
            )
            chat_model = escape(str(meta.get("chat_model", resolve_chat_model())))
            embedding_model = escape(
                str(meta.get("embedding_model", resolve_embedding_model()))
            )
            st.markdown('<div class="lumina-sidebar-kicker">02 / Indexed document</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="lumina-meta">
                    <div class="lumina-meta-file">
                        <strong>{escape(meta["filename"])}</strong>
                        <span>{escape(meta["file_type"])} document</span>
                    </div>
                    <div class="lumina-meta-grid">
                        <div><span>Pages / parts</span><strong>{meta["total_pages"]}</strong></div>
                        <div><span>Text chunks</span><strong>{meta["total_chunks"]}</strong></div>
                        <div><span>Chunk / overlap</span><strong>{chunk_size} / {chunk_overlap}</strong></div>
                        <div><span>Top-k sources</span><strong>{retrieval_k}</strong></div>
                        <div><span>Min. relevance</span><strong>{min_relevance_score:.2f}</strong></div>
                    </div>
                    <div class="lumina-meta-footer">CHAT&nbsp;&nbsp;{chat_model}<br>EMBED&nbsp;{embedding_model}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("Tutup dokumen aktif", width="stretch"):
                reset_document_state()
                st.session_state.uploader_key = st.session_state.get("uploader_key", 0) + 1
                st.rerun()

        if st.button("Bersihkan percakapan", width="stretch"):
            st.session_state.messages = []
            st.rerun()


def render_chat_download() -> None:
    """Build the export after this run's answer has been saved."""
    if not st.session_state.messages:
        return
    doc_name = st.session_state.document_meta["filename"]
    clean_export_name = re.sub(r'[\\/*?:"<>|]', "-", doc_name).strip("-") or "dokumen"
    st.sidebar.download_button(
        label="Unduh percakapan (.md)",
        data=export_chat_markdown(st.session_state.messages, doc_name),
        file_name=f"lumina-chat-{clean_export_name}.md",
        mime="text/markdown",
        on_click="ignore",
        width="stretch",
    )


def render_main_header(meta: dict | None = None) -> None:
    if meta:
        filename = escape(str(meta.get("filename", "Dokumen aktif")))
        pages = meta.get("total_pages", "—")
        chunks = meta.get("total_chunks", "—")
        st.markdown(
            f"""
            <div class="lumina-main-header">
                <div>
                    <div class="lumina-eyebrow">Lumina Doc / Research desk</div>
                    <h1>Ajukan pertanyaan.<br>Temukan intinya.</h1>
                    <p class="lumina-header-copy">Jawaban dirangkum dari dokumen aktif, dengan jejak sumber yang bisa kamu buka kembali kapan saja.</p>
                </div>
                <div class="lumina-header-index"><strong>SESSION 01</strong>CONTEXT-FIRST<br>ANSWERING</div>
            </div>
            <div class="lumina-document-strip">
                <div class="lumina-document-name">{filename}</div>
                <div><span class="lumina-document-meta">{pages} halaman · {chunks} chunks</span><span class="lumina-status-pill">READY</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        """
        <div class="lumina-main-header">
            <div>
                <div class="lumina-eyebrow">Lumina Doc / Research desk</div>
                <h1>Baca lebih cepat.<br>Tanyakan apa saja.</h1>
                <p class="lumina-header-copy">Ruang kerja untuk memahami dokumen panjang tanpa kehilangan konteks. Unggah satu file, lalu biarkan isinya memandu percakapan.</p>
            </div>
            <div class="lumina-header-index"><strong>WORKSPACE 01</strong>PRIVATE DOCUMENT<br>ANALYSIS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chat() -> None:
    meta = st.session_state.document_meta
    render_main_header(meta)

    if st.session_state.qa_chain is None:
        st.markdown(
            """
            <div class="lumina-empty">
                <div class="lumina-empty-top">
                    <h2>Mulai dari satu dokumen yang ingin kamu pahami.</h2>
                    <div class="lumina-empty-number">01</div>
                </div>
                <div class="lumina-empty-body">
                    <p>Pilih berkas dokumen (PDF, DOCX, EPUB, TXT, atau MD) dari panel kiri. Google membuat embedding dari potongan teks dokumen. Lumina menyimpan indeks pencarian secara lokal.</p>
                    <div class="lumina-feature-grid">
                        <div class="lumina-feature"><div class="lumina-feature-index">A / 01</div><strong>Context-first</strong><span>Jawaban fokus pada isi dokumen aktif.</span></div>
                        <div class="lumina-feature"><div class="lumina-feature-index">B / 02</div><strong>Source trail</strong><span>Telusuri halaman dan potongan sumber.</span></div>
                        <div class="lumina-feature"><div class="lumina-feature-index">C / 03</div><strong>Multi-format</strong><span>PDF, DOCX, EPUB, TXT, dan MD siap dibaca.</span></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if not st.session_state.messages:
        st.markdown(
            """
            <div style="background: var(--lumina-white); border: 1px solid var(--lumina-line); border-radius: 14px; padding: 1.25rem 1.5rem; margin: 0 auto 1.5rem; max-width: 930px;">
                <div style="font-size: 0.72rem; font-family: 'DM Mono', monospace; color: var(--lumina-lime-deep); text-transform: uppercase; margin-bottom: 0.35rem;">Siap untuk tanya jawab</div>
                <div style="font-size: 0.95rem; font-weight: 700; color: var(--lumina-ink); margin-bottom: 0.4rem;">Dokumen berhasil diindeks. Coba tanyakan:</div>
                <ul style="font-size: 0.86rem; color: var(--lumina-muted); line-height: 1.6; margin: 0; padding-left: 1.2rem;">
                    <li><em>"Apa ringkasan utama dari dokumen ini?"</em></li>
                    <li><em>"Jelaskan poin-poin penting atau kesimpulan dokumen ini."</em></li>
                    <li><em>"Apa saja topik atau bab yang dibahas?"</em></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sumber jawaban"):
                    for source in message["sources"]:
                        st.markdown(source, unsafe_allow_html=True)

    # The widget truncates pasted text. Keep one extra character so the server
    # can reject an oversized question instead of sending a truncated version.
    question = st.chat_input(
        f"Tanyakan isi dokumen (maksimal {MAX_QUESTION_LENGTH} karakter)",
        max_chars=MAX_QUESTION_LENGTH + 1,
    )
    if question is None:
        return
    try:
        question = normalize_question(question)
    except ValueError:
        st.warning(f"Masukkan pertanyaan sepanjang 1 hingga {MAX_QUESTION_LENGTH} karakter.")
        return
    if not rate_limit_question():
        return

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer_started_at = time.perf_counter()
        try:
            with st.spinner("Mencari jawaban di dokumen..."):
                answer_stream, source_documents = stream_question(
                    st.session_state.qa_chain,
                    question,
                    chat_history=st.session_state.messages,
                )
                source_documents = label_sources(source_documents, meta["filename"])
                source_stats = document_text_stats(source_documents)
                sources = format_sources(source_documents)
                source_lines = format_source_lines(source_documents)
                answer = str(st.write_stream(answer_stream) or "").strip()
                if not answer:
                    answer = "Tidak ditemukan informasi yang relevan di dokumen untuk menjawab pertanyaan ini."
                    st.markdown(answer)
                if sources:
                    with st.expander("Sumber jawaban"):
                        for source in sources:
                            st.markdown(source, unsafe_allow_html=True)
                audit_event(
                    "question_answered",
                    question_length=len(question),
                    question_estimated_tokens=estimate_token_count(question),
                    answer_length=len(answer),
                    answer_estimated_tokens=estimate_token_count(answer),
                    source_count=len(sources),
                    retrieved_context_chars=source_stats["text_chars"],
                    retrieved_context_estimated_tokens=source_stats["estimated_tokens"],
                    answer_duration_ms=duration_ms(answer_started_at),
                )
        except Exception as exc:
            answer = classify_user_error(exc, "question_answering")
            audit_event(
                "question_error",
                question_length=len(question),
                error_type=type(exc).__name__,
                answer_duration_ms=duration_ms(answer_started_at),
            )
            st.error(answer)
            return

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "source_lines": source_lines,
        }
    )


def format_sources(source_documents) -> list[str]:
    sources: list[str] = []
    references = build_source_references(
        list(source_documents),
        snippet_length=SOURCE_SNIPPET_LENGTH,
    )

    for reference in references:
        title = escape(f"[{reference.number}] {reference.filename}")
        page = escape(reference.page)
        section = escape(reference.section)
        section_html = f"<br>{section}" if section else ""
        score_html = (
            f"<br>Relevansi: {reference.relevance_score:.2f}"
            if reference.relevance_score is not None
            else ""
        )
        snippet_html = (
            f'<div class="lumina-source-snippet">{escape(reference.snippet)}</div>'
            if reference.snippet
            else ""
        )
        sources.append(
            '<div class="lumina-source">'
            f'<div class="lumina-source-title">{title}</div>'
            f"Halaman/bagian: {page}{section_html}{score_html}{snippet_html}</div>"
        )

    return sources


def format_source_snippet(text: str, max_length: int = SOURCE_SNIPPET_LENGTH) -> str:
    return escape(normalize_source_snippet(text, max_length))


def main() -> None:
    configure_page()
    initialize_state()

    if not authenticate_session():
        st.stop()
    try:
        load_environment()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    render_sidebar()
    render_chat()
    render_chat_download()


if __name__ == "__main__":
    main()
