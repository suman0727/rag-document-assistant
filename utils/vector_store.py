# utils/vector_store.py
# ─────────────────────────────────────────────────────────────────
# Manages the FAISS vector index.
#
# What is FAISS?
#   Facebook AI Similarity Search — stores all chunk embeddings
#   and finds the nearest (most similar) ones in milliseconds.
#   Think of it as a library index that searches by meaning.
#
# Persistence:
#   The index is saved to disk so you don't re-embed documents
#   every time you restart the application.
# ─────────────────────────────────────────────────────────────────

import os
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from config import VECTOR_STORE_DIR


def create_vector_store(
    chunks: List[Document],
    embedding_model: HuggingFaceEmbeddings
) -> FAISS:
    """
    Embed all chunks and build a FAISS index.
    This is the most time-consuming step — run once, then save.
    """
    print(f"[VectorStore] Embedding {len(chunks)} chunks into FAISS index...")
    store = FAISS.from_documents(chunks, embedding_model)
    print("[VectorStore] Index created\n")
    return store


def save_vector_store(store: FAISS) -> None:
    """Persist the FAISS index to disk for reuse across sessions."""
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    store.save_local(VECTOR_STORE_DIR)
    print(f"[VectorStore] Index saved to: {VECTOR_STORE_DIR}\n")


def load_vector_store(embedding_model: HuggingFaceEmbeddings) -> FAISS:
    """Load a previously saved FAISS index from disk."""
    if not os.path.exists(VECTOR_STORE_DIR):
        raise FileNotFoundError(
            f"No saved index at '{VECTOR_STORE_DIR}'. "
            "Run the indexing pipeline first."
        )

    store = FAISS.load_local(
        VECTOR_STORE_DIR,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True
    )
    print(f"[VectorStore] Index loaded from: {VECTOR_STORE_DIR}\n")
    return store