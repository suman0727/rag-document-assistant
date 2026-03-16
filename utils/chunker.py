# utils/chunker.py
# ─────────────────────────────────────────────────────────────────
# Splits large documents into smaller overlapping chunks.
#
# Why chunking is necessary:
#   LLMs have a token limit — you can't pass an entire document.
#   We split into chunks, store them, and only retrieve the
#   most relevant ones per query.
#
# Why overlap matters:
#   If a sentence spans the boundary between two chunks,
#   overlap ensures both chunks contain that sentence.
# ─────────────────────────────────────────────────────────────────

from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into fixed-size overlapping chunks.

    RecursiveCharacterTextSplitter splits at natural boundaries:
    paragraph → line → sentence → word (in that priority order)
    This preserves readability within each chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    print(f"[Chunker] {len(documents)} document(s) → {len(chunks)} chunks")
    print(f"[Chunker] Settings: size={CHUNK_SIZE} chars, overlap={CHUNK_OVERLAP} chars\n")
    return chunks