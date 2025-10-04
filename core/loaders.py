from pathlib import Path
from PyPDF2 import PdfReader

def load_text_from_pdf(path: str) -> str:
    text = []
    reader = PdfReader(path)
    for page in reader.pages:
        text.append(page.extract_text() or "")
    return "\n".join(text)

def iter_documents(kb_path: str):
    kb = Path(kb_path)
    for p in kb.rglob("*"):
        if p.suffix.lower() in {".pdf", ".txt", ".md"}:
            if p.suffix.lower() == ".pdf":
                yield p, load_text_from_pdf(str(p))
            else:
                yield p, p.read_text(encoding="utf-8", errors="ignore")
