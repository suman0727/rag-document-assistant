# app/streamlit_app.py
# ─────────────────────────────────────────────────────────────────
# Streamlit UI for the Enterprise Document Intelligence System.
#
# Features:
#   - Upload PDF, TXT, DOCX files
#   - Index documents into FAISS vector store
#   - Ask questions in natural language
#   - See answers with source attribution
#   - Chat history within session
# ─────────────────────────────────────────────────────────────────

import os
import sys
import tempfile
import streamlit as st

# Add project root to path so imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.document_loader import load_document
from utils.chunker import chunk_documents
from utils.embedder import load_embedding_model
from utils.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
)
from utils.rag_pipeline import run_rag_pipeline
from models.llm_loader import load_llm
from config import VECTOR_STORE_DIR


# ── Page Config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Document Intelligence System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a2e;
    }
    .subtitle {
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .status-card {
        padding: 1rem;
        border-radius: 8px;
        background: #f8f9fa;
        margin-bottom: 0.5rem;
    }
    .source-tag {
        display: inline-block;
        background: #e8f4f8;
        color: #2c7be5;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.8rem;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State ─────────────────────────────────────────────────
# Streamlit re-runs on every interaction.
# session_state persists objects across re-runs.
def init_session():
    defaults = {
        "vector_store": None,
        "llm": None,
        "chat_history": [],
        "indexed_files": [],
        "llm_loaded": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()


# ── Header ────────────────────────────────────────────────────────
st.markdown('<p class="main-title">📄 Document Intelligence System</p>',
            unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload company documents and ask questions in natural language.</p>',
            unsafe_allow_html=True)
st.divider()


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Setup")

    # ── Step 1: Load LLM ─────────────────────────────────────────
    st.subheader("Step 1 — Load AI Model")

    if not st.session_state.llm_loaded:
        if st.button("🤖 Load AI Model", use_container_width=True, type="primary"):
            with st.spinner("Connecting to Groq API..."):
                try:
                    st.session_state.llm = load_llm()
                    st.session_state.llm_loaded = True
                    st.rerun()
                except EnvironmentError as e:
                    st.error(str(e))
    else:
        st.success("✅ AI Model Ready")

    st.divider()

    # ── Step 2: Upload & Index Documents ─────────────────────────
    st.subheader("Step 2 — Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, DOCX"
    )

    if uploaded_files:
        st.caption(f"{len(uploaded_files)} file(s) selected")

    if st.button("📥 Index Documents", use_container_width=True,
                 disabled=not uploaded_files):
        with st.spinner("Processing documents..."):
            try:
                all_chunks = []
                progress   = st.progress(0, text="Loading documents...")

                for i, file in enumerate(uploaded_files):
                    # Save to temp file so loader can read it
                    suffix = os.path.splitext(file.name)[-1]
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=suffix
                    ) as tmp:
                        tmp.write(file.read())
                        tmp_path = tmp.name

                    docs   = load_document(tmp_path)
                    for doc in docs:
                        doc.metadata["source"]=file.name

                    chunks = chunk_documents(docs)
                    all_chunks.extend(chunks)
                    os.unlink(tmp_path)

                    progress.progress(
                        (i + 1) / len(uploaded_files),
                        text=f"Processed: {file.name}"
                    )

                # Build and save vector store
                progress.progress(0.9, text="Building search index...")
                embedder = load_embedding_model()
                store    = create_vector_store(all_chunks, embedder)
                save_vector_store(store)

                st.session_state.vector_store   = store
                st.session_state.indexed_files  = [f.name for f in uploaded_files]
                progress.progress(1.0, text="Done!")
                st.success(
                    f"✅ Indexed {len(all_chunks)} chunks "
                    f"from {len(uploaded_files)} file(s)"
                )

            except Exception as e:
                st.error(f"Indexing failed: {e}")

    st.divider()

    # ── Step 3: Load Existing Index ───────────────────────────────
    st.subheader("Step 3 — Or Load Saved Index")

    if st.button("📂 Load Existing Index", use_container_width=True):
        try:
            with st.spinner("Loading saved index..."):
                embedder = load_embedding_model()
                st.session_state.vector_store  = load_vector_store(embedder)
                st.session_state.indexed_files = ["Previously indexed documents"]
            st.success("✅ Index loaded!")
        except FileNotFoundError:
            st.error("No saved index found. Upload and index documents first.")

    st.divider()

    # ── System Status ─────────────────────────────────────────────
    st.subheader("System Status")

    col1, col2 = st.columns(2)
    col1.metric("AI Model",  "✅ On"  if st.session_state.llm_loaded    else "❌ Off")
    col2.metric("Index",     "✅ On"  if st.session_state.vector_store  else "❌ Off")

    if st.session_state.indexed_files:
        st.caption("Indexed files:")
        for f in st.session_state.indexed_files:
            st.caption(f"  📄 {f}")


# ── Main Area ─────────────────────────────────────────────────────
left_col, right_col = st.columns([3, 1])

with left_col:

    # ── Setup Warning ─────────────────────────────────────────────
    if not st.session_state.llm_loaded or not st.session_state.vector_store:
        st.info(
            "👈 **To get started:**\n\n"
            "1. Click **Load AI Model** in the sidebar\n"
            "2. Upload documents OR load existing index\n"
            "3. Ask your question below"
        )

    # ── Chat History ──────────────────────────────────────────────
    for turn in st.session_state.chat_history:
        with st.chat_message("user", avatar="🧑"):
            st.write(turn["question"])

        with st.chat_message("assistant", avatar="🤖"):
            st.write(turn["answer"])

            # Show sources inline under each answer
            if turn.get("sources"):
                unique_sources = list(set(turn["sources"]))
                source_html = " ".join(
                    f'<span class="source-tag">📄 {s}</span>'
                    for s in unique_sources
                )
                st.markdown(
                    f'<div style="margin-top:8px">{source_html}</div>',
                    unsafe_allow_html=True
                )

    # ── Question Input ────────────────────────────────────────────
    question = st.chat_input(
        placeholder="Ask a question about your documents...",
        disabled=(
            not st.session_state.llm_loaded or
            not st.session_state.vector_store
        )
    )

    if question:
        # Show user message immediately
        with st.chat_message("user", avatar="🧑"):
            st.write(question)

        # Generate and show answer
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Searching documents..."):
                status = st.empty()
                status.caption("🔍 Searching vector store...")
                chunks = st.session_state.vector_store.similarity_search(
                question, k=4
                )

                status.caption("🤖 Generating answer with Llama 3...")
                result = run_rag_pipeline(
                    question=question,
                    vector_store=st.session_state.vector_store,
                    llm=st.session_state.llm
                )
                status.empty()
            st.write(result["answer"])

            # Source tags
            unique_sources = list(set(
                os.path.basename(c.metadata.get("source", "unknown"))
                for c in result["source_chunks"]
            ))
            source_html = " ".join(
                f'<span class="source-tag">📄 {s}</span>'
                for s in unique_sources
            )
            st.markdown(
                f'<div style="margin-top:8px">{source_html}</div>',
                unsafe_allow_html=True
            )

            # Expandable source chunks for transparency
            with st.expander("🔍 View retrieved document sections"):
                for i, chunk in enumerate(result["source_chunks"], 1):
                    src  = os.path.basename(
                        chunk.metadata.get("source", "unknown")
                    )
                    page = chunk.metadata.get("page", "N/A")
                    score =result.get("scores", [])[i-1] if result.get("scores") else None

                    col_a, col_b =st.columns([3,1])
                    col_a.markdown(f"**Chunk {i}** - `{src}` | Page `{page}`")
                    if score is not None:
                        relevance = max(0, 100 - int(score *100))
                        col_b.metric("Relevance", f"{relevance}%")

                    st.text(chunk.page_content[:400])
                    if i < len(result["source_chunks"]):
                        st.divider()

        # Save to chat history
        st.session_state.chat_history.append({
            "question": question,
            "answer":   result["answer"],
            "sources":  unique_sources
        })


# ── Right Column — Quick Actions ──────────────────────────────────
with right_col:
    st.subheader("💡 Sample Questions")

    sample_questions = [
        "What is the refund window?",
        "How many leave days do I get?",
        "Explain clause 5 of the contract",
        "What is the notice period?",
        "Can I work from home?",
        "What is the late payment penalty?",
    ]

    for q in sample_questions:
        st.button(
            q,
            key=f"sample_{q}",
            use_container_width=True,
            disabled=(
                not st.session_state.llm_loaded or
                not st.session_state.vector_store
            )
        )

    st.divider()

    # Clear chat
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()