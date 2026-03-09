"""
ai-rag-chatbot — RAG Chatbot Application
LLM: llama.cpp (TheBloke/Mistral-7B-Instruct-v0.1-GGUF)
Vector DB: chromadb | Embedding: BAAI/bge-small-en-v1.5
"""

import os
import tempfile
import streamlit as st
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_SERVER_URL  = os.getenv("MODEL_SERVER_URL",  "http://localhost:8080/v1")
MODEL_NAME        = os.getenv("MODEL_NAME",        "TheBloke/Mistral-7B-Instruct-v0.1-GGUF")
VECTOR_DB         = os.getenv("VECTOR_DB",         "chromadb")
EMBEDDING_MODEL   = os.getenv("EMBEDDING_MODEL",   "BAAI/bge-small-en-v1.5")
MAX_TOKENS        = int(os.getenv("MAX_TOKENS",    "512"))
TOP_K             = int(os.getenv("TOP_K",         "3"))

llm_client   = OpenAI(base_url=MODEL_SERVER_URL, api_key="not-required")
embed_model  = SentenceTransformer(EMBEDDING_MODEL)

# ── Vector store (lazy init) ──────────────────────────────────────────────────
def get_vector_store():
    if VECTOR_DB == "chromadb":
        import chromadb
        client = chromadb.Client()
        return client.get_or_create_collection("rag_docs")
    else:  # pgvector — requires PGVECTOR_URL env var
        raise NotImplementedError("pgvector support: set PGVECTOR_URL and install psycopg2")

# ── Document ingestion ────────────────────────────────────────────────────────
def ingest_text(text: str, doc_name: str, collection) -> int:
    """Chunk text, embed, and upsert into the vector store."""
    chunk_size = 500
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    embeddings = embed_model.encode(chunks).tolist()
    ids = [f"{doc_name}_{i}" for i in range(len(chunks))]
    collection.upsert(ids=ids, documents=chunks, embeddings=embeddings)
    return len(chunks)

# ── Retrieval + generation ────────────────────────────────────────────────────
def answer(question: str, collection) -> str:
    q_emb = embed_model.encode([question]).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=TOP_K)
    docs = results.get("documents", [[]])[0]
    context = "\n\n".join(docs)
    prompt = (
        f"Answer the question using ONLY the context below. "
        f"If the answer is not in the context, say 'I don't know'.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    resp = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_TOKENS,
        temperature=0.1,
    )
    return resp.choices[0].message.content or ""

# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="ai-rag-chatbot", page_icon="📚", layout="wide")
st.title("📚 ai-rag-chatbot")
st.caption(f"LLM: **{MODEL_NAME}** | Vector DB: **{VECTOR_DB}** | Embedding: **{EMBEDDING_MODEL}**")

if "collection" not in st.session_state:
    with st.spinner("Initialising vector store…"):
        try:
            st.session_state.collection = get_vector_store()
            st.session_state.doc_count = 0
        except Exception as exc:
            st.error(f"❌ Vector store error: {exc}")
            st.stop()

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📥 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload .txt or .md files to build your knowledge base",
        type=["txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("📥 Ingest Documents"):
        total = 0
        for f in uploaded_files:
            text = f.read().decode("utf-8", errors="ignore")
            n = ingest_text(text, f.name, st.session_state.collection)
            total += n
        st.success(f"✅ Ingested {len(uploaded_files)} file(s) → {total} chunks added")
        st.session_state.doc_count += len(uploaded_files)

    if st.session_state.get("doc_count", 0):
        st.info(f"📊 {st.session_state.doc_count} document(s) in knowledge base")

with col2:
    st.subheader("💬 Ask a Question")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask something about your documents…"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and answering…"):
                try:
                    reply = answer(question, st.session_state.collection)
                except Exception as exc:
                    reply = f"❌ Error: {exc}"
                st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
