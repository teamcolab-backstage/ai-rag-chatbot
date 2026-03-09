# ── Stage 1: builder ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder
WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime
RUN useradd --uid 1001 --create-home appuser
USER appuser
WORKDIR /home/appuser/app
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY --chown=appuser:appuser . .

ENV MODEL_SERVER_URL="http://localhost:8080/v1"
ENV MODEL_NAME="TheBloke/Mistral-7B-Instruct-v0.1-GGUF"
ENV VECTOR_DB="chromadb"
ENV EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"
ENV TOP_K="3"

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=10s CMD curl -f http://localhost:8501/_stcore/health || exit 1
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
