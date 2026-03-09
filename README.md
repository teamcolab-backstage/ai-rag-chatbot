# ai-rag-chatbot

> **Owner:** group:default/team-transformation | **System:** system:default/unisys

A RAG-powered chatbot that answers questions from uploaded documents

**LLM:** `llama.cpp` — `TheBloke/Mistral-7B-Instruct-v0.1-GGUF`
**Vector DB:** `chromadb` | **Embedding:** `BAAI/bge-small-en-v1.5`

## Quick Start

```bash
pip install -r requirements.txt
export MODEL_SERVER_URL=http://localhost:8080/v1
export VECTOR_DB=chromadb
streamlit run app.py
```
