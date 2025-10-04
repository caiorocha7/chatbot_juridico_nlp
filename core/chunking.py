from typing import List, Tuple
from .utils import normalize_text

def simple_chunk(text: str, max_tokens: int = 512, overlap: int = 64) -> List[str]:
    """Chunk simplista por número aproximado de tokens (usa palavras como proxy)."""
    words = normalize_text(text).split()
    if not words:
        return []
    step = max_tokens - overlap if max_tokens > overlap else max_tokens
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + max_tokens])
        chunks.append(chunk)
    return chunks

def chunk_with_meta(doc_path: str, text: str, max_tokens: int, overlap: int):
    chunks = simple_chunk(text, max_tokens, overlap)
    return [(c, {"source_path": doc_path}) for c in chunks]
