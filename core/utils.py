from dataclasses import dataclass
from typing import List, Dict, Any
import re, unicodedata

def normalize_text(text: str) -> str:
    text = text.strip()
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text)

@dataclass
class RetrievedDoc:
    doc_id: str
    title: str
    snippet: str
    score: float
    source_path: str

@dataclass
class RetrievalResult:
    query: str
    docs: List[RetrievedDoc]

@dataclass
class GenerationOutput:
    answer: str
    used_rag: bool
    confidence: float
    citations: List[Dict[str, Any]]  # {title, path, score}
    disclaimer: str
    explanation: str  # por que RAG/não-RAG
