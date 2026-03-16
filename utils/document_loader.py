# utils/document_loader.py
# ─────────────────────────────────────────────────────────────────
# Loads PDF, TXT, and DOCX files into LangChain Document objects.
#
# Each Document contains:
#   .page_content → the raw extracted text
#   .metadata     → source filename, page number, etc.
# ─────────────────────────────────────────────────────────────────

import os
from typing import List
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def load_document(file_path: str) -> List[Document]:
    """
    Load a single file and return a list of Document objects.
    Automatically selects the correct loader based on file extension.
    """
    ext = os.path.splitext(file_path)[-1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: '{ext}'. "
            f"Supported types: {SUPPORTED_EXTENSIONS}"
        )

    loaders = {
        ".pdf":  PyPDFLoader(file_path),
        ".txt":  TextLoader(file_path, encoding="utf-8"),
        ".docx": Docx2txtLoader(file_path),
    }

    documents = loaders[ext].load()
    print(f"  [Loader] {os.path.basename(file_path)} → {len(documents)} page(s)")
    return documents


def load_all_documents(data_dir: str) -> List[Document]:
    """
    Scan a directory and load all supported documents.
    Skips unsupported file types silently.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: '{data_dir}'")

    files = [
        f for f in os.listdir(data_dir)
        if os.path.splitext(f)[-1].lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        raise FileNotFoundError(
            f"No supported documents found in '{data_dir}'. "
            f"Add PDF, TXT, or DOCX files."
        )

    print(f"[Loader] Found {len(files)} document(s) in '{data_dir}'")

    all_docs = []
    for filename in files:
        docs = load_document(os.path.join(data_dir, filename))
        all_docs.extend(docs)

    print(f"[Loader] Total pages loaded: {len(all_docs)}\n")
    return all_docs