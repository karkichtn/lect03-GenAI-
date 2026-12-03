from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf

def split_text(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    