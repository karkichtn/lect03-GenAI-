from pathlib import Path
from pypdf import PdfReader

DEFAULT_PDF_PATH = Path(__file__).resolve().parent / "sample.pdf"


def load_pdf(path=DEFAULT_PDF_PATH):
    """Extract and return text from all pages of a PDF file."""
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages_text).strip()


if __name__ == "__main__":
    text = load_pdf()
    print(text[:300])