from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from ollama import ResponseError
from load import load_pdf
from split import split_text

load_dotenv()


def build_vector_store(chunks, model="nomic-embed-text", embeddings=None):
    """Embed text chunks and store them in an InMemoryVectorStore."""
    texts = [
        chunk.page_content if hasattr(chunk, "page_content") else str(chunk)
        for chunk in chunks
    ]
    if not texts:
        raise ValueError("Cannot build vector store from empty chunks.")

    embedder = embeddings if embeddings is not None else OllamaEmbeddings(model=model)
    try:
        return InMemoryVectorStore.from_texts(
            texts=texts,
            embedding=embedder,
        )
    except ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Start it with `ollama serve` "
            f"and ensure `{model}` is pulled (`ollama pull {model}`)."
        ) from exc
    except ResponseError as exc:
        raise RuntimeError(
            f"Ollama failed to embed with model `{model}`: {exc}. "
            f"Try pulling it with `ollama pull {model}`."
        ) from exc


if __name__ == "__main__":
    chunks = split_text(load_pdf())
    store = build_vector_store(chunks)
    print(f"Built vector store with {len(chunks)} chunks: {store}")
