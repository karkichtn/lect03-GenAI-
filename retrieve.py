from embed import build_vector_store
from load import load_pdf
from split import split_text


def _ensure_vector_store(vector_store, pdf_path):
    """Build a vector store from the PDF if one was not supplied."""
    if vector_store is not None:
        return vector_store
    text = load_pdf() if pdf_path is None else load_pdf(pdf_path)
    chunks = split_text(text)
    return build_vector_store(chunks)


def retrieve(query, vector_store=None, k=3, pdf_path=None):
    """Retrieve the top-k matching Document chunks for a query."""
    store = _ensure_vector_store(vector_store, pdf_path)
    return store.similarity_search(query, k=k)


def retrieve_with_scores(query, vector_store=None, k=3, pdf_path=None):
    """Retrieve the top-k matching (Document, score) pairs for a query."""
    store = _ensure_vector_store(vector_store, pdf_path)
    return store.similarity_search_with_score(query, k=k)


retrieve_chunks = retrieve_with_scores


if __name__ == "__main__":
    question = "How does text splitting work?"
    results = retrieve_with_scores(question, k=3)
    for i, (doc, score) in enumerate(results, start=1):
        print(f"\nResult {i} (score={score:.4f}):")
        print(doc.page_content)
