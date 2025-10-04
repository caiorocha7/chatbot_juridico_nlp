from sentence_transformers import SentenceTransformer
import faiss, os, json
import numpy as np
from pathlib import Path
import torch  # <— novo

class FaissStore:
    def __init__(self, embedding_model: str, index_path: str):
        self.model_name = embedding_model
        # === GPU se disponível ===
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # SentenceTransformer aceita device="cuda"
        self.model = SentenceTransformer(embedding_model, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index_path = index_path
        self.metadata = []
        # FAISS: deixaremos em CPU (simples e suficiente)
        self.index = faiss.IndexFlatIP(self.dim)

    def add(self, texts, metas):
        # encode já sai no device, mas retornamos para numpy float32
        vecs = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        self.index.add(np.array(vecs, dtype=np.float32))
        self.metadata.extend(metas)

    def search(self, query: str, top_k: int = 5):
        qv = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        scores, idxs = self.index.search(qv, top_k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append((idx, float(score)))
        return results

    def save(self):
        p = Path(self.index_path)
        p.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p/"index.faiss"))
        (p/"meta.json").write_text(json.dumps(self.metadata, ensure_ascii=False), encoding="utf-8")

    def load(self):
        p = Path(self.index_path)
        self.index = faiss.read_index(str(p/"index.faiss"))
        self.metadata = json.loads((p/"meta.json").read_text(encoding="utf-8"))