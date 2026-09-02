"""
Entry point. Run this file to chat with your PDF:

    python src/main.py

If the vector store doesn't exist yet, it's built automatically from the
PDF on first run.
"""

import os

import config
from ingest import build_vectorstore


def vectorstore_exists() -> bool:
    """Check whether ingest.py has already been run (vectorstore/ has data)."""
    return os.path.isdir(config.VECTORSTORE_DIR) and bool(
        os.listdir(config.VECTORSTORE_DIR)
    )


def chat_loop():
    # Imported here (not at the top) so ingestion can finish first —
    # chatbot.py loads a Claude client and the retriever, which expects
    # the vector store to already exist.
    from chatbot import answer

    print("\nChatbot ready. Ask a question about the document.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if not question:
            continue

        try:
            response = answer(question)
        except Exception as e:
            print(f"[Error] {e}")
            continue

        print(f"Bot: {response}\n")


if __name__ == "__main__":
    if not vectorstore_exists():
        print("No vector store found yet — building it from the PDF...\n")
        build_vectorstore()
        print()

    chat_loop()
