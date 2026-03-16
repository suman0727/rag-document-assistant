# utils/embedder.py
# ─────────────────────────────────────────────────────────────────
# Converts text into numerical vectors (embeddings).
#
# What is an embedding?
#   A list of numbers representing the MEANING of text.
#   "Annual leave policy" and "How many vacation days?"
#   will have similar vectors even though words differ.
#   This is what powers semantic (meaning-based) search.
#
# Model: all-MiniLM-L6-v2
#   → 384-dimensional vectors
#   → Runs on CPU, only 22MB
#   → Excellent speed/accuracy tradeoff
# ─────────────────────────────────────────────────────────────────

from langchain_huggingface import HuggingFaceEmbeddings
from config import EMBEDDING_MODEL


def load_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load and return the sentence transformer embedding model.

    normalize_embeddings=True ensures vectors have unit length,
    which makes cosine similarity equivalent to dot product —
    faster and more accurate for FAISS search.
    """
    print(f"[Embedder] Loading: {EMBEDDING_MODEL}")

    model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print("[Embedder] Embedding model ready\n")
    return model