from embed import build_vector_store
from load import load_pdf
from split import split_text


def retrieve_chunks(query, vector_store=None, k=3, pdf_path=None):
    """Retrieve the top-k matching chunks and similarity scores for a query."""
    if vector_store is None:
        text = load_pdf() if pdf_path is None else load_pdf(pdf_path)
        chunks = split_text(text)
        vector_store = build_vector_store(chunks)
    return vector_store.similarity_search_with_score(query, k=k)


if __name__ == "__main__":
    question = "How does text splitting work?"
    results = retrieve_chunks(question, k=3)
    for i, (doc, score) in enumerate(results, start=1):
        print(f"\nResult {i} (score={score:.4f}):")
        print(doc.page_content)
