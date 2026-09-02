"""
All tunable settings for the project live here, so nothing is hardcoded
in the middle of the ingest/retrieve/chat logic.
"""

import os
from pathlib import Path

# --- Paths -------------------------------------------------------------

# Root of the project (the rag_chatbot/ folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The PDF we're building a chatbot for.
# Change this if your file has a different name.
PDF_PATH = PROJECT_ROOT / "data" / "Joseph_Bible_Story_100_Lines.pdf"

# Where ChromaDB will store its files on disk
VECTORSTORE_DIR = str(PROJECT_ROOT / "vectorstore")

# Name of the collection (like a "table") inside ChromaDB
COLLECTION_NAME = "joseph_bible_story"

# --- Chunking ------------------------------------------------------------
# We split the PDF text into overlapping chunks so each chunk is small
# enough to embed well, but still has enough context to be useful.

CHUNK_SIZE = 500        # characters per chunk
CHUNK_OVERLAP = 100     # overlap between consecutive chunks

# --- Embeddings ----------------------------------------------------------
# This model runs locally (no API key needed, no cost) and turns text
# into vectors for semantic search.

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- Retrieval -------------------------------------------------------------

TOP_K = 4  # how many chunks to retrieve per question

# --- LLM (the model that generates the final answer) --------------------

CLAUDE_MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 500

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using \
ONLY the provided context from a document. If the answer isn't in the \
context, say you don't know based on the document — don't make things up."""
