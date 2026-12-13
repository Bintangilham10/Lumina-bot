# Lumina Doc

Lumina Doc is an AI-powered document chatbot for PDF, DOCX, EPUB, TXT, and MD files. It uses Google Gemini, LangChain, and ChromaDB to index uploaded documents and answer questions from their contents.

App title: **Lumina Doc - Chatbot Dokumen Cerdas**

## Features

- PDF, DOCX, EPUB, TXT, and MD document loading
- Google Gemini 3.6 Flash for document question answering
- Multi-turn conversation context support for follow-up questions
- Google Generative AI embeddings (`gemini-embedding-001`) with local ChromaDB storage
- Streamlit web UI with Indonesian language support
- Streaming answers in the web chat
- Staged upload progress for document processing
- Web controls for chunking, retrieval, relevance threshold, model, temperature, and indexing limits
- Export chat history to Markdown (.md) and close active document controls
- Optional Streamlit password gate, per-session/global auth and question rate limiting, and audit logging
- Privacy-safe audit metrics for processing latency, answer latency, and approximate context size
- File signature checks for PDF, DOCX, EPUB, TXT, and MD uploads
- ZIP safety limits for DOCX and EPUB uploads to reduce decompression-bomb risk
- CLI chatbot with conversation history for terminal workflows
- CLI reuse of persisted Chroma collections for unchanged documents and chunking settings
- Dockerfile and CI workflow with unit tests, dependency audit, and image build checks
- Numbered source citations for retrieved document evidence
- Optional minimum relevance score guard to suppress weak document matches
- Document metadata display: filename, pages/sections, and total chunks
- Source metadata and snippets for retrieved answers

## Project Structure

```text
lumina-doc/
├── .env.example
├── .dockerignore
├── .github/
│   ├── dependabot.yml
│   └── workflows/
│       ├── ci.yml
│       └── live-smoke.yml
├── .gitignore
├── Dockerfile
├── README.md
├── requirements.txt
├── main.py
├── app.py
├── core/
│   ├── __init__.py
│   ├── chatbot.py
│   ├── embedder.py
│   ├── loader.py
│   └── splitter.py
├── tests/
│   ├── test_app.py
│   ├── test_audit.py
│   ├── test_chatbot.py
│   ├── test_cli.py
│   ├── test_embedder.py
│   ├── test_helpers.py
│   ├── test_live_smoke.py
│   ├── test_loader.py
│   ├── test_model_config.py
│   ├── test_security.py
│   ├── test_sources.py
│   ├── test_splitter.py
│   └── test_web_flow.py
├── data/
│   └── .gitkeep
└── utils/
    ├── __init__.py
    ├── audit.py
    ├── helpers.py
    ├── security.py
    └── sources.py
```

## Requirements

- Python 3.11 (tested in Docker and CI)
- Google Gemini API key from Google AI Studio

## Installation

1. Create and activate a virtual environment:

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment variables:

```bash
cp .env.example .env
```

Replace `your_key_here` in `.env` with your API key. If you already have a configuration, update both model names and the allowed model lists. The [Gemini model schedule](https://ai.google.dev/gemini-api/docs/deprecations) lists retired models.

```env
GOOGLE_API_KEY=your_key_here
GEMINI_CHAT_MODEL=gemini-3.6-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
LUMINA_APP_PASSWORD=
LUMINA_SESSION_LIFETIME_MINUTES=120
LUMINA_EMBEDDING_BATCH_SIZE=100
LUMINA_MAX_AUTH_ATTEMPTS_PER_MINUTE=5
LUMINA_MAX_GLOBAL_AUTH_ATTEMPTS_PER_MINUTE=30
LUMINA_MAX_INDEXES_PER_MINUTE=5
LUMINA_MAX_GLOBAL_INDEXES_PER_MINUTE=30
LUMINA_MAX_QUESTIONS_PER_MINUTE=20
LUMINA_MAX_GLOBAL_QUESTIONS_PER_MINUTE=120
LUMINA_AUDIT_LOG_PATH=
LUMINA_ALLOWED_CHAT_MODELS=gemini-3.6-flash,gemini-3.5-flash-lite
LUMINA_ALLOWED_EMBEDDING_MODELS=gemini-embedding-001
```

## Streamlit Usage

Run the web app:

```bash
streamlit run app.py
```

Open the local Streamlit URL, upload a PDF, DOCX, EPUB, TXT, or MD file from the sidebar, then ask questions in Bahasa Indonesia or English.

The server caps each web upload at 55 MB, 500 pages or sections, and 1,000 chunks. The sidebar lets you lower these limits. A new file, chunk size, overlap, or embedding model starts a new conversation. Changing the chat model, retrieval settings, or temperature keeps your history. [Gemini 3.6 and newer](https://ai.google.dev/gemini-api/docs/text-generation) use automatic sampling, so the temperature control is disabled for those models.

Removing the upload, closing the document, or reaching the session time limit clears the active conversation and document. Download your conversation first if you need a copy.

## CLI Usage

Run with a document path:

```bash
python main.py path/to/document.pdf
```

Or start the CLI and enter the path when prompted:

```bash
python main.py
```

Use `exit`, `quit`, or `q` to close the chatbot.

Useful CLI options:

| Option | Description |
| --- | --- |
| `--chunk-size` | Maximum characters per chunk. Default: `1000` |
| `--chunk-overlap` | Characters shared between adjacent chunks. Default: `200` |
| `--retrieval-k` | Number of chunks retrieved for each question. Default: `4` |
| `--min-relevance-score` | Minimum retrieval relevance score from `0` to `1`. Default: `0`, which disables score filtering |
| `--persist-dir` | Directory for persisted ChromaDB collections. Default: `chroma_db` |
| `--rebuild-index` | Recreate embeddings even if a matching persisted collection already exists |
| `--chat-model` | Override `GEMINI_CHAT_MODEL` for one run |
| `--embedding-model` | Override `GEMINI_EMBEDDING_MODEL` for one run |
| `--embedding-batch-size` | Batch size for embedding chunk indexing. Default: `100` |
| `--temperature` | Response randomness from `0` to `1` on models that support it. Defaults to `0.2` |
| `--hide-sources` | Hide source snippets in terminal answers |
| `--max-file-size-mb` | Reject files larger than this before indexing. Default: `55`. Use `0` to disable |
| `--max-pages` | Reject documents with more pages/sections than this. Default: `500`. Use `0` to disable |
| `--max-chunks` | Reject documents that produce more chunks than this. Default: `1000`. Use `0` to disable |
| `--debug` | Print full tracebacks for troubleshooting |

Example with retrieval tuning:

```bash
python main.py path/to/document.pdf --chunk-size 1200 --chunk-overlap 180 --retrieval-k 5
```

## Testing

Run the test suite:

```bash
python -m unittest discover -s tests
```

Optional live Gemini smoke test:

```bash
LUMINA_LIVE_TEST=1 GOOGLE_API_KEY=your_key_here python -m unittest tests.test_live_smoke
```

On Windows PowerShell:

```powershell
$env:LUMINA_LIVE_TEST="1"; $env:GOOGLE_API_KEY="your_key_here"; python -m unittest tests.test_live_smoke
```

The live test sends a synthetic document to Gemini and checks retrieval, a regular answer, and a streamed answer. It reads the model names from the process environment. To run it in GitHub Actions, configure the `GOOGLE_API_KEY` secret and the `GEMINI_CHAT_MODEL` and `GEMINI_EMBEDDING_MODEL` repository variables. Run **Live Gemini Smoke** manually from the Actions tab. Empty model variables select the application defaults.

Before every production deploy, run the live smoke test with the same `GEMINI_CHAT_MODEL` and `GEMINI_EMBEDDING_MODEL` values that will be deployed. Model availability varies by project. Resolve any test failure before deploying.

## Production Deployment

Build and run with Docker:

```bash
docker build -t lumina-doc .
docker run --rm -p 8501:8501 --env-file .env lumina-doc
```

For public or shared deployments, set `LUMINA_APP_PASSWORD`, keep `GOOGLE_API_KEY` in deployment secrets, and put the container behind HTTPS. Set `LUMINA_AUDIT_LOG_PATH` to enable JSONL audit logs that record metadata such as upload outcomes, filename hash and extension, rate-limit events, answer/error events, latency, and approximate context size without storing raw filenames, document text, or raw questions.

The Docker image runs the Streamlit app as a non-root `lumina` user. If you mount a host directory for CLI ChromaDB persistence or audit logs, make sure the mounted path is writable by the container user.

The GitHub Actions workflow runs unit tests, `pip check`, `pip-audit`, and a Docker image build on every push and pull request. Dependabot checks Python packages and GitHub Actions weekly.

## How It Works

1. `core/loader.py` extracts text and metadata from PDF, DOCX, EPUB, TXT, or MD files.
2. `core/splitter.py` splits text with `RecursiveCharacterTextSplitter` using `chunk_size=1000` and `chunk_overlap=200`.
3. `core/embedder.py` creates Google Generative AI embeddings (`gemini-embedding-001`) and stores vectors in ChromaDB.
4. `core/chatbot.py` creates a lightweight retrieval QA flow with Gemini 3.6 Flash and multi-turn context support.
5. `app.py` and `main.py` provide Streamlit and CLI interfaces.

## Environment Variables

| Name | Description |
| --- | --- |
| `GOOGLE_API_KEY` | Google Gemini API key used by LangChain Google GenAI integrations |
| `GEMINI_CHAT_MODEL` | Optional Gemini chat model override. Defaults to `gemini-3.6-flash` |
| `GEMINI_EMBEDDING_MODEL` | Optional embedding model override. Defaults to `gemini-embedding-001` |
| `LUMINA_APP_PASSWORD` | Optional Streamlit password gate. Leave blank for local development without auth |
| `LUMINA_SESSION_LIFETIME_MINUTES` | Session lifetime in minutes before requiring re-authentication. Defaults to `120`. Use `0` to disable |
| `LUMINA_EMBEDDING_BATCH_SIZE` | Batch size for embedding chunk indexing. Defaults to `100` |
| `LUMINA_MAX_AUTH_ATTEMPTS_PER_MINUTE` | Password attempt limit for the Streamlit password gate. Defaults to `5`. Use `0` to disable |
| `LUMINA_MAX_GLOBAL_AUTH_ATTEMPTS_PER_MINUTE` | Process-wide password attempt limit across Streamlit sessions. Defaults to `30`. Use `0` to disable |
| `LUMINA_MAX_INDEXES_PER_MINUTE` | Per-session web indexing attempts per minute. Defaults to `5`. Use `0` to disable. |
| `LUMINA_MAX_GLOBAL_INDEXES_PER_MINUTE` | Process-wide web indexing attempts per minute. Defaults to `30`. Use `0` to disable. |
| `LUMINA_MAX_QUESTIONS_PER_MINUTE` | Per-session Streamlit question limit. Defaults to `20`. Use `0` to disable |
| `LUMINA_MAX_GLOBAL_QUESTIONS_PER_MINUTE` | Process-wide Streamlit question limit across sessions. Defaults to `120`. Use `0` to disable |
| `LUMINA_AUDIT_LOG_PATH` | Optional JSONL audit log path. Leave blank to disable audit logging |
| `LUMINA_ALLOWED_CHAT_MODELS` | Comma-separated chat model allowlist for the Streamlit selector |
| `LUMINA_ALLOWED_EMBEDDING_MODELS` | Comma-separated embedding model allowlist for the Streamlit selector |

## Index storage and privacy

- The CLI writes to `chroma_db/` by default. Each index key covers the document hash, file format, parser version, chunking settings, and embedding model. Existing installations create a new index on first use after this update. Older collections are left in place.
- The CLI checks the stored chunk IDs against the current document before reuse. `--rebuild-index` builds a new collection and replaces its `.current` pointer only after verification. Back up the entire persistence directory, including these pointer files.
- Streamlit caches up to 10 indexes per process. An active session can retain its index after eviction. The cache omits upload names and local paths. Closing a document clears the session, but identical content can remain in the shared cache until eviction or process restart.
- Use a single replica for process-wide rate limits. Multiple replicas need a shared store for usage counters and coordination of cached indexes.
- Files are parsed locally. Gemini receives all text chunks to create embeddings, then receives search queries, recent successful conversation turns, and relevant excerpts to answer questions. Only upload documents that you can share with that provider.
