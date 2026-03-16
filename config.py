# config.py
# ─────────────────────────────────────────────────────────────────
# Central configuration for the RAG pipeline.
# Change settings here — never hardcode values in other files.
# ─────────────────────────────────────────────────────────────────

import os

# ── File Paths ────────────────────────────────────────────────────
DATA_DIR          = "data/"
VECTOR_STORE_DIR  = "vector_store/faiss_index"

# ── Chunking ──────────────────────────────────────────────────────
# Larger chunks = more context per retrieval, but less precise
# Smaller chunks = more precise, but may miss surrounding context
CHUNK_SIZE        = 800       # Increased from 500 to capture more context
CHUNK_OVERLAP     = 150       # Increased overlap reduces boundary misses

# ── Embedding Model ───────────────────────────────────────────────
# all-MiniLM-L6-v2: fast, lightweight, good for semantic search
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"

# ── LLM (Groq) ────────────────────────────────────────────────────
LLM_MODEL         = "llama-3.1-8b-instant"

# ── Retrieval ─────────────────────────────────────────────────────
TOP_K             = 6       # Increased from 4 — catches more relevant chunks

# ── Generation ────────────────────────────────────────────────────
MAX_TOKENS        = 512
TEMPERATURE       = 0.1       # Lower = more factual, less creative

# ── API Keys ──────────────────────────────────────────────────────
GROQ_API_KEY      = os.environ.get("GROQ_API_KEY")