"""
Ingestion pipeline: reads the PDF, splits it into overlapping chunks,
embeds each chunk, and stores the result in a local ChromaDB collection.

Run this file directly to (re)build the vector store:
    python src/ingest.py
"""

from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

import config


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Read every page of the PDF and return all its text as one string."""
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Couldn't find a PDF at {pdf_path}. "
            f"Put your PDF in the data/ folder and check PDF_PATH in config.py."
        )

    reader = PdfReader(str(pdf_path))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    full_text = "\n".join(pages_text)

    if not full_text.strip():
        raise ValueError(
            "No extractable text found in the PDF. "
            "It might be a scanned/image-only PDF, which needs OCR first."
        )

    return full_text


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping chunks of roughly `chunk_size` characters.

    Overlap keeps sentences that get cut off at a chunk boundary from
    losing their context entirely — the next chunk repeats a bit of the
    previous one.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def build_vectorstore():
    """Full pipeline: extract -> chunk -> embed -> save to ChromaDB."""
    print(f"Reading PDF: {config.PDF_PATH}")
    text = extract_text_from_pdf(config.PDF_PATH)

    print("Splitting into chunks...")
    chunks = chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    print(f"Created {len(chunks)} chunks")

    print(f"Loading embedding model ({config.EMBEDDING_MODEL})...")
    embedder = SentenceTransformer(config.EMBEDDING_MODEL)

    print("Embedding chunks...")
    embeddings = embedder.encode(chunks, show_progress_bar=True).tolist()

    print("Saving to ChromaDB...")
    client = chromadb.PersistentClient(path=config.VECTORSTORE_DIR)

    # Start fresh each time we ingest, so old/duplicate chunks don't linger.
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass  # collection didn't exist yet — that's fine

    collection = client.create_collection(config.COLLECTION_NAME)

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))],
    )

    print(f"Done. Stored {len(chunks)} chunks in '{config.COLLECTION_NAME}'.")


if __name__ == "__main__":
    build_vectorstore()
