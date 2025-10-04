import os, pandas as pd
from sacrebleu.metrics import BLEU
from core.rag_pipeline import RAGPipeline

def main():
    rag = RAGPipeline(
        kb_path=os.getenv("KB_PATH", "./data/knowledge_base"),
        index_path=os.getenv("FAISS_INDEX_PATH", "./data/faiss_index"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
        top_k=int(os.getenv("TOP_K", "5")),
        bm25_top=int(os.getenv("BM25_TOP", "8")),
        generation_model=os.getenv("GENERATION_MODEL", "google/flan-t5-base"),
    )
    rag.build_or_load()

    df = pd.read_csv("data/datasets/rag_qa_test.csv")
    bleu = BLEU()
    hyps, refs = [], []
    for _, row in df.iterrows():
        out = rag.answer(row["question"])
        hyps.append(out.answer)
        refs.append([row["answer"]])
    print("BLEU:", bleu.corpus_score(hyps, refs))
    print("P@5: calcule manualmente com base na sua anotação de relevância.")

if __name__ == "__main__":
    main()
