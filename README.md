# Lecture 03 — RAG Pipeline & Document Ingestion

Modular Retrieval-Augmented Generation (RAG) pipeline built with Python, PyPDF, LangChain, and Ollama, plus an Excel inspection script.

## Pipeline Modules

1. `load.py` — Extracts text from a PDF file (`load_pdf`) using `pypdf.PdfReader` (defaults to `sample.pdf`).
2. `split.py` — Splits extracted text into overlapping chunks (`split_text`) with `RecursiveCharacterTextSplitter`.
3. `embed.py` — Generates embeddings with `OllamaEmbeddings` (`nomic-embed-text`) and builds an `InMemoryVectorStore` (`build_vector_store`).
4. `retrieve.py` — Performs similarity search over the vector store (`retrieve`, `retrieve_with_scores`).
5. `ask.py` — Formats retrieved context and generates grounded answers using `ChatOllama` (`llama3.2`).
6. `rag_eval.py` — Evaluates retrieval hit rate, keyword recall, answer hit rate, and latency against a `golden_set` of questions.
7. `excel_ext.py` — Reads all sheets of `sample.xlsx` using `pandas` and `openpyxl`.

## Setup

Create a Python 3.12 virtual environment and install dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirement.txt
```

Start Ollama and pull the required models:

```bash
ollama serve
ollama pull nomic-embed-text
ollama pull llama3.2
```

## Usage

```bash
.venv/bin/python load.py
.venv/bin/python split.py
.venv/bin/python embed.py
.venv/bin/python retrieve.py
.venv/bin/python ask.py "What is Retrieval-Augmented Generation?"
.venv/bin/python rag_eval.py
.venv/bin/python excel_ext.py
```
