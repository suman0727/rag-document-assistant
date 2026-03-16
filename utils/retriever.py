# utils/retriever.py

from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from typing import List, Tuple
from config import TOP_K_RESULTS


def retrieve_relevant_chunks(
    query: str,
    vector_store: FAISS,
    k: int = TOP_K_RESULTS
) -> List[Document]:
    """
    Retrieve the top-k most semantically similar chunks for a query.
    
    The retriever:
    1. Embeds the query using the same model used for documents
    2. Computes cosine similarity between query vector and all chunk vectors
    3. Returns the k closest chunks
    """
    print(f"[Retriever] Searching for top-{k} chunks for query: '{query}'")

    results = vector_store.similarity_search(
        query=query,
        k=k
    )

    print(f"[Retriever] Retrieved {len(results)} chunks.")
    return results


def retrieve_with_scores(
    query: str,
    vector_store: FAISS,
    k: int = TOP_K_RESULTS
) -> List[Tuple[Document, float]]:
    """
    Same as above, but also returns similarity scores.
    Useful for debugging — you can see HOW relevant each chunk is.
    Score closer to 1.0 = more similar.
    """
    results_with_scores = vector_store.similarity_search_with_score(
        query=query,
        k=k
    )

    for doc, score in results_with_scores:
        print(f"  Score: {score:.4f} | Source: {doc.metadata.get('source', 'N/A')}")

    return results_with_scores
# ```

# ---

# ## 10. Step 6 — LLM Integration

# ### How Retrieved Chunks Are Passed to the LLM

# The retrieved chunks become the **context** in the prompt. The LLM is instructed to answer *only* based on this context. This is called **prompt engineering** for RAG.
# ```
# CONTEXT:
# [Chunk 1 text]
# [Chunk 2 text]
# [Chunk 3 text]

# QUESTION: What is the annual leave policy?

# INSTRUCTIONS: Answer using only the provided context. If the answer is not in the context, say "I don't have enough information."

# ANSWER: