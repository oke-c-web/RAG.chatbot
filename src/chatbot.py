"""
Combines retrieval with the Claude API to produce a grounded answer.
"""

import os

from anthropic import Anthropic
from dotenv import load_dotenv

import config
from retriever import retrieve_relevant_chunks

load_dotenv()  # reads ANTHROPIC_API_KEY from .env

_client = None


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key or api_key == "your-api-key-here":
            raise RuntimeError(
                "ANTHROPIC_API_KEY is missing. Copy .env.example to .env "
                "and paste in a real key from https://console.anthropic.com/"
            )
        _client = Anthropic(api_key=api_key)
    return _client


def build_prompt(question: str, chunks: list[str]) -> str:
    """Assemble the retrieved context and the question into one prompt."""
    context = "\n\n---\n\n".join(chunks)
    return (
        f"Context from the document:\n\n{context}\n\n"
        f"---\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the context above."
    )


def answer(question: str) -> str:
    """
    The main entry point: retrieve relevant chunks for the question,
    build a prompt, and ask Claude to answer using only that context.
    """
    chunks = retrieve_relevant_chunks(question)

    if not chunks:
        return "I couldn't find anything relevant in the document for that."

    prompt = build_prompt(question, chunks)
    client = _get_client()

    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=config.MAX_TOKENS,
        system=config.SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.content[0].text
