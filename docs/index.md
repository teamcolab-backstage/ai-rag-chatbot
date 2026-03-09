# ai-rag-chatbot

> **Owner:** group:default/team-transformation | **System:** system:default/unisys | **Status:** Experimental

A RAG-powered chatbot that answers questions from uploaded documents

## Architecture

```
User Browser
    │ HTTP :8501
    ▼
Streamlit App (app.py)
  ├── Upload docs → chunk → embed → upsert
  │                   ▼
  │           Vector DB (chromadb)
  │                   │
  └── Question → embed → similarity search (top-$TOP_K)
                    ↓
              Retrieved context
                    ↓
  ┌─────────────────────────────────┐
  │  LLM: llama.cpp │
  │  Model: TheBloke/Mistral-7B-Instruct-v0.1-GGUF │
  └─────────────────────────────────┘
                    ↓
              Answer displayed
```

## Running Locally

```bash
pip install -r requirements.txt

# Set up environment
export MODEL_SERVER_URL=http://localhost:8080/v1
export MODEL_NAME=TheBloke/Mistral-7B-Instruct-v0.1-GGUF
export VECTOR_DB=chromadb
export EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

streamlit run app.py
# → http://localhost:8501
```

## Configuration

| Env Variable | Description | Default |
|---|---|---|
| `MODEL_SERVER_URL` | LLM server endpoint | `http://localhost:8080/v1` |
| `MODEL_NAME` | LLM model identifier | `TheBloke/Mistral-7B-Instruct-v0.1-GGUF` |
| `VECTOR_DB` | Vector database backend | `chromadb` |
| `EMBEDDING_MODEL` | SentenceTransformer model | `BAAI/bge-small-en-v1.5` |
| `TOP_K` | Number of chunks retrieved per query | `3` |
| `PGVECTOR_URL` | PostgreSQL connection string (pgvector only) | — |

## Switching Vector DB

- **ChromaDB** (default): zero-config, in-process. Perfect for development.
- **pgvector**: requires PostgreSQL with `pgvector` extension. Set `VECTOR_DB=pgvector` and `PGVECTOR_URL=postgresql://user:pass@host:5432/db`. Uncomment pgvector deps in `requirements.txt`.

## Deployment

Container: `jfrog.company.com/ai-apps/ai-rag-chatbot`
Namespace: `development`
