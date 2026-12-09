from pathlib import Path
import time

from load import load_pdf
from split import split_text
from embed import build_vector_store
from retrieve import retrieve
from ask import ask

pdf_path = Path(__file__).resolve().parent / "sample.pdf"

GOLDEN_SET = [
    (
        "Which library extracts raw text from PDF files in Step 1?",
        "pypdf",
        "Step 1 - Document Loading: pypdf extracts raw text from PDF files.",
    ),
    (
        "Why does Step 2 break long documents into overlapping chunks?",
        "context is preserved",
        "documents into smaller overlapping chunks so context is preserved.",
    ),
    (
        "Where are the dense vector representations of chunks stored in Step 3?",
        "InMemoryVectorStore",
        "dense vector representation stored in an InMemoryVectorStore.",
    ),
]


def main():
    chunks = split_text(load_pdf(pdf_path))
    store = build_vector_store(chunks)

    hits, rrs, grounded, correctness, times = [], [], [], [], []

    for i, (question, ref_answer, ref_chunk) in enumerate(GOLDEN_SET, 1):
        start = time.time()
        retrieved_chunks = retrieve(question, store)
        context = "\n\n".join(c.page_content for c in retrieved_chunks)
        answer = ask(question, context)
        times.append(time.time() - start)

        rank = next(
            (idx for idx, c in enumerate(retrieved_chunks, 1) if ref_chunk.lower() in c.page_content.lower()),
            None,
        )
        hits.append(1 if rank else 0)
        rrs.append(1 / rank if rank else 0)
        grounded.append(1 if ref_chunk.lower() in context.lower() else 0)
        correctness.append(1 if ref_answer.lower() in answer.lower() else 0)

        print(f"\nQ{i}: {question}")
        print(f"Answer     : {answer}")
        print(f"Hit={hits[-1]} | RR={rrs[-1]:.2f} | Grounded={grounded[-1]} | Correct={correctness[-1]} | Time={times[-1]:.2f}s")

    n = len(GOLDEN_SET)
    print("\n=== Evaluation Summary ===")
    print(f"Hit Rate    : {sum(hits) / n:.0%}")
    print(f"MRR         : {sum(rrs) / n:.2f}")
    print(f"Groundedness: {sum(grounded) / n:.0%}")
    print(f"Correctness : {sum(correctness) / n:.0%}")
    print(f"Avg Time    : {sum(times) / n:.2f}s")


if __name__ == "__main__":
    main()
