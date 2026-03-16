# main.py
# ─────────────────────────────────────────────────────────────────
# Command-line interface for the RAG system.
# Use this to test the pipeline without opening the Streamlit UI.
#
# Usage:
#   python main.py              → builds index + starts Q&A
#   python main.py --reindex    → force rebuild index
# ─────────────────────────────────────────────────────────────────

import os
import sys
import argparse

from utils.document_loader import load_all_documents
from utils.chunker import chunk_documents
from utils.embedder import load_embedding_model
from utils.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store
)
from utils.rag_pipeline import run_rag_pipeline
from models.llm_loader import load_llm
from config import DATA_DIR, VECTOR_STORE_DIR


def build_index():
    """Load documents, chunk, embed, and save FAISS index."""
    print("\n── Building Index ───────────────────────────────────")
    docs    = load_all_documents(DATA_DIR)
    chunks  = chunk_documents(docs)
    embedder = load_embedding_model()
    store   = create_vector_store(chunks, embedder)
    save_vector_store(store)
    return store, embedder


def load_index():
    """Load existing FAISS index from disk."""
    print("\n── Loading Existing Index ───────────────────────────")
    embedder = load_embedding_model()
    store    = load_vector_store(embedder)
    return store, embedder


def interactive_qa(store, llm):
    """Simple interactive Q&A loop."""
    print("\n── RAG System Ready ─────────────────────────────────")
    print("Type your question and press Enter.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        result = run_rag_pipeline(question, store, llm)

        print(f"\nAnswer: {result['answer']}")
        print(f"Sources: {list(set(
            os.path.basename(c.metadata.get('source', '?'))
            for c in result['source_chunks']
        ))}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Document Assistant")
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force rebuild the vector index"
    )
    args = parser.parse_args()

    # Build or load index
    if args.reindex or not os.path.exists(VECTOR_STORE_DIR):
        store, _ = build_index()
    else:
        store, _ = load_index()

    # Load LLM and start Q&A
    llm = load_llm()
    interactive_qa(store, llm)