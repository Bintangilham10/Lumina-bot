FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt


FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501

WORKDIR /app

RUN groupadd --system lumina \
    && useradd --system --gid lumina --home-dir /app --shell /usr/sbin/nologin lumina

COPY requirements.txt .
COPY --from=builder /wheels /wheels
RUN python -m pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

COPY --chown=lumina:lumina app.py main.py ./
COPY --chown=lumina:lumina core/ ./core/
COPY --chown=lumina:lumina utils/ ./utils/
COPY --chown=lumina:lumina .streamlit/config.toml ./.streamlit/config.toml
RUN mkdir -p /app/chroma_db /app/logs \
    && chown -R lumina:lumina /app

USER lumina

VOLUME ["/app/chroma_db", "/app/logs"]

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; p=os.getenv('STREAMLIT_SERVER_PORT','8501'); urllib.request.urlopen(f'http://127.0.0.1:{p}/_stcore/health', timeout=5)"

CMD ["streamlit", "run", "app.py"]
