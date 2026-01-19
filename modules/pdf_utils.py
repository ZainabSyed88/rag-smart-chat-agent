# modules/pdf_utils.py
from PyPDF2 import PdfReader  # or whichever PDF lib you use

def load_pdf_text(file_path: str):
    reader = PdfReader(file_path)
    text = ""
    page_map = {}
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        text += page_text + "\n"
        page_map[i] = page_text
    return text, page_map
