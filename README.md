# RAG Chatbot — Q&A over a PDF

A small Retrieval-Augmented Generation (RAG) chatbot that answers questions
using only the content of a PDF you provide (by default,
`data/Joseph_Bible_Story_100_Lines.pdf`).

## How it works (the pipeline)

1. **Ingest** (`src/ingest.py`) — reads the PDF, splits it into small
   overlapping text chunks, turns each chunk into a vector (an "embedding"),
   and stores those vectors in a local vector database (ChromaDB).
2. **Retrieve** (`src/retriever.py`) — when you ask a question, it's also
   turned into a vector, and the database returns the chunks whose vectors
   are closest in meaning (semantic search).
3. **Generate** (`src/chatbot.py`) — the retrieved chunks + your question are
   put into a prompt and sent to Claude, which answers using only that
   context.

```
Your question → embed → search vector DB → top chunks
                                              ↓
                          chunks + question → Claude → answer
```

## Project structure

```
rag_chatbot/
├── README.md
├── requirements.txt
├── .env.example
├── data/                 # put your PDF(s) here
├── vectorstore/          # auto-created — stores embeddings, don't edit by hand
└── src/
    ├── config.py         # all settings live here
    ├── ingest.py         # PDF -> chunks -> embeddings -> vector DB
    ├── retriever.py      # searches the vector DB
    ├── chatbot.py        # builds the prompt, calls Claude, returns the answer
    └── main.py           # the command-line program you run
```

## Setup

1. Install Python 3.9+ if you don't already have it.
2. Open a terminal in this folder and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your Anthropic API key:
   ```bash
   cp .env.example .env
   # then edit .env and paste your key
   ```
   Get a key at https://console.anthropic.com/
4. Put your PDF in the `data/` folder. It should already be named
   `Joseph_Bible_Story_100_Lines.pdf` — if yours has a different name,
   update `PDF_PATH` in `src/config.py`.

## Run it

```bash
python src/main.py
```

The first run will ingest the PDF (build the vector database) automatically.
After that, it starts a chat loop:

```
You: Who was Joseph's father?
Bot: ...
You: quit
```

To force a re-ingest (e.g. after changing the PDF), delete the
`vectorstore/` folder and run again.

## Files explained

| File | What it does |
|---|---|
| `src/config.py` | All the tunable settings in one place: file paths, chunk size, chunk overlap, how many chunks to retrieve, which models to use |
| `src/ingest.py` | Extracts text from the PDF, splits into overlapping chunks, embeds them, saves to ChromaDB |
| `src/retriever.py` | Given a question, returns the most relevant chunks from ChromaDB |
| `src/chatbot.py` | Combines retrieved chunks + question into a prompt, calls the Claude API, returns the answer |
| `src/main.py` | Entry point — runs ingestion if needed, then starts the interactive chat loop |

## Extending this later

- Swap `data/` for a folder of many PDFs and loop over them in `ingest.py`.
- Add conversation memory (pass prior turns into the prompt).
- Add a simple web UI (Flask/Streamlit) on top of `chatbot.py`'s `answer()` function.
