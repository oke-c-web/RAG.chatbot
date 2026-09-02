"""
Given a question, finds the most semantically relevant chunks from the
vector store built by ingest.py.
"""

import chromadb
from sentence_transformers import SentenceTransformer

import config

# Loaded once and reused, since loading the model is the slow part.
_embedder = None
_collection = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=config.VECTORSTORE_DIR)
        _collection = client.get_collection(config.COLLECTION_NAME)
    return _collection


def retrieve_relevant_chunks(question: str, top_k: int = None) -> list[str]:
    """
    Turn the question into a vector, search the vector store, and return
    the `top_k` most relevant chunks of text (best match first).
    """
    top_k = top_k or config.TOP_K

    embedder = _get_embedder()
    collection = _get_collection()

    question_embedding = embedder.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=top_k,
    )

    # results["documents"] is a list of lists (one list per query) —
    # we only ever send one query at a time, so take the first list.
    return results["documents"][0]
