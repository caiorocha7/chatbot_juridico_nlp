from rank_bm25 import BM25Okapi
from typing import List
from .vector_store import FaissStore
from .utils import RetrievedDoc, RetrievalResult
import os

class HybridRetriever:
    def __init__(self, store: FaissStore, bm25_docs: List[str], bm25_meta: List[dict]):
        tokenized = [d.split() for d in bm25_docs]
        self.bm25 = BM25Okapi(tokenized)
        self.bm25_docs = bm25_docs
        self.bm25_meta = bm25_meta
        self.store = store

    def retrieve(self, query: str, k_sem=5, k_bm25=8) -> RetrievalResult:
        # Semântico
        sem_hits = self.store.search(query, top_k=k_sem)
        sem_docs = []
        for idx, score in sem_hits:
            meta = self.store.metadata[idx]
            sem_docs.append(RetrievedDoc(
                doc_id=f"sem:{idx}", title=os.path.basename(meta.get("source_path", "")),
                snippet=self.bm25_docs[idx][:300], score=score, source_path=meta.get("source_path", "")
            ))
        # BM25
        bm_scores = self.bm25.get_scores(query.split())
        top_idx = bm_scores.argsort()[-k_bm25:][::-1]
        bm_docs = [RetrievedDoc(
            doc_id=f"bm:{i}", title=os.path.basename(self.bm25_meta[i].get("source_path", "")),
            snippet=self.bm25_docs[i][:300], score=float(bm_scores[i]),
            source_path=self.bm25_meta[i].get("source_path", "")
        ) for i in top_idx]
        # Fusão simples
        combined = {d.source_path: d for d in sem_docs}
        for d in bm_docs:
            if d.source_path in combined:
                combined[d.source_path].score += d.score
            else:
                combined[d.source_path] = d
        ranked = sorted(combined.values(), key=lambda x: x.score, reverse=True)
        return RetrievalResult(query=query, docs=ranked)
