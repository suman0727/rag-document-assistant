# utils/rag_pipeline.py

import os
from typing import List, Dict
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from config import TOP_K


PROMPT_TEMPLATE = """You are a precise document assistant. \
Answer questions using ONLY the context provided below.

Rules:
- Use only information from the context
- If the answer is clearly stated, give it directly and concisely
- If the answer is NOT in the context, respond with exactly:
  "This information is not available in the provided documents."
- Never guess or use outside knowledge

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def _format_context(chunks: List[Document]) -> str:
    """Combine retrieved chunks into a single readable context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = os.path.basename(chunk.metadata.get("source", "unknown"))
        page   = chunk.metadata.get("page", "N/A")
        parts.append(
            f"[Source {i}: {source} | Page {page}]\n{chunk.page_content}"
        )
    return "\n\n---\n\n".join(parts)


def run_rag_pipeline(
    question: str,
    vector_store: FAISS,
    llm: ChatGroq,
    top_k: int = TOP_K
) -> Dict:
    """Execute the full RAG pipeline for a single question."""

    # ── Default answer in case anything fails ─────────────────────
    # This is what caused your error — answer was never given
    # a default value before being returned
    answer  = "Sorry, I was unable to generate an answer. Please try again."
    chunks  = []
    context = ""

    try:
        # Step 1 — Semantic search
        chunks = vector_store.similarity_search(question, k=top_k)

        if not chunks:
            answer = "No relevant documents found. Please index documents first."
            return {
                "answer":        answer,
                "source_chunks": [],
                "context_used":  ""
            }

        # Step 2 — Format context
        context = _format_context(chunks)

        # Step 3 — Build prompt
        prompt = PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )

        # Step 4 — Call Groq API
        response = llm.invoke([HumanMessage(content=prompt)])
        answer   = response.content.strip()

        # Edge case — if LLM returns empty string
        if not answer:
            answer = "The model returned an empty response. Please try again."

    except Exception as e:
        answer = f"An error occurred while generating the answer: {str(e)}"
        print(f"[RAG] ❌ Error: {e}")

    return {
        "answer":        answer,
        "source_chunks": chunks,
        "context_used":  context
    }

### Why this happened
# ```
# BEFORE:                         AFTER:
#                                 answer = "default..."  ← assigned first
# try:                            try:
#     ...                             ...
#     answer = response.content       answer = response.content
#                                 except:
# return {"answer": answer}           answer = "error message"
#          ↑                      
#   if LLM call failed,           return {"answer": answer}
#   answer was never set,                  ↑
#   so Python crashed                 always has a value now