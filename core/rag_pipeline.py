from .vector_store import FaissStore
from .retrievers import HybridRetriever
from .chunking import chunk_with_meta
from .loaders import iter_documents
from .generator import Generator
from .utils import GenerationOutput
from dotenv import load_dotenv
import os

class RAGPipeline:
    def __init__(self, kb_path: str, index_path: str, embedding_model: str, top_k=5, bm25_top=8,
                 max_chunk=512, overlap=64, generation_model: str = "google/flan-t5-base"):
        load_dotenv()
        self.kb_path = kb_path
        self.store = FaissStore(embedding_model, index_path)
        self.top_k = top_k
        self.bm25_top = bm25_top
        self.max_chunk = max_chunk
        self.overlap = overlap
        self.generator = Generator(generation_model)
        self._bm25_docs, self._bm25_meta = [], []

    def build_or_load(self):
        # (Re)indexar do zero para simplicidade
        texts, metas = [], []
        for path, text in iter_documents(self.kb_path):
            for chunk, meta in chunk_with_meta(str(path), text, self.max_chunk, self.overlap):
                texts.append(chunk)
                metas.append(meta)
                self._bm25_docs.append(chunk)
                self._bm25_meta.append(meta)
        self.store.add(texts, metas)
        self.store.save()
        self.retriever = HybridRetriever(self.store, self._bm25_docs, self._bm25_meta)

    def answer(self, query: str) -> GenerationOutput:
        result = self.retriever.retrieve(query, k_sem=self.top_k, k_bm25=self.bm25_top)
        contexts = [d.snippet for d in result.docs[: self.top_k]]
        gen = self.generator.generate(query, contexts)
        citations = [{"title": d.title, "path": d.source_path, "score": d.score} for d in result.docs[: self.top_k]]
        if result.docs:
            mx = max(d.score for d in result.docs)
            conf = sum(d.score/(mx+1e-6) for d in result.docs[: self.top_k]) / min(self.top_k, len(result.docs))
        else:
            conf = 0.0
        disclaimer = ("Não é aconselhamento jurídico. Consulte um(a) advogado(a) para seu caso específico.")
        return GenerationOutput(
            answer=gen, used_rag=True, confidence=float(conf), citations=citations,
            disclaimer=disclaimer, explanation="RAG utilizado para fundamentar a resposta com fontes."
        )
