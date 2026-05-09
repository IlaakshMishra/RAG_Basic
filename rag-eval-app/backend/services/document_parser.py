"""Convert raw uploaded files into LangChain `Document` chunks.

Supports PDF, DOCX, TXT, and Markdown. Each chunk carries metadata
(`source`, `page`, `chunk_index`) used downstream for citations.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyMuPDFLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_settings


_SUPPORTED_EXT = {".pdf", ".txt", ".md", ".docx"}


def _splitter() -> RecursiveCharacterTextSplitter:
    cfg = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=cfg.CHUNK_SIZE,
        chunk_overlap=cfg.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len,
    )


def _load(path: Path) -> List[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return PyMuPDFLoader(str(path)).load()
    if ext == ".docx":
        return Docx2txtLoader(str(path)).load()
    if ext in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8").load()
    raise ValueError(f"Unsupported file extension: {ext}")


def parse(file_bytes: bytes, filename: str) -> List[Document]:
    """Parse raw bytes into a list of chunked `Document` objects.

    Metadata schema (each chunk):
        source       — original filename
        page         — 1-based page number when known (PDF), else 0
        chunk_index  — position of chunk within the file
    """
    ext = Path(filename).suffix.lower()
    if ext not in _SUPPORTED_EXT:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(_SUPPORTED_EXT)}"
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        raw_docs = _load(tmp_path)
        chunks = _splitter().split_documents(raw_docs)
    finally:
        tmp_path.unlink(missing_ok=True)

    enriched: List[Document] = []
    for idx, chunk in enumerate(chunks):
        page = chunk.metadata.get("page")
        if isinstance(page, int):
            page = page + 1 if page < 1 else page  # PyMuPDF is 0-based
        enriched.append(
            Document(
                page_content=chunk.page_content,
                metadata={
                    "source": filename,
                    "page": int(page) if isinstance(page, (int, float)) else 0,
                    "chunk_index": idx,
                },
            )
        )
    return enriched
