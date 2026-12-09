from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf


def split_text(text, chunk_size=100, chunk_overlap=20):
    """Split text into overlapping chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


if __name__ == "__main__":
    chunks = split_text(load_pdf())
    print(f"Total chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks[:3], start=1):
        print(f"--- Chunk {i} ---\n{chunk}")