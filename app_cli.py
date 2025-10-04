#!/usr/bin/env python3
import argparse, json, os, sys
from pathlib import Path
from dotenv import load_dotenv
from core.policy import decide_policy
from core.rag_pipeline import RAGPipeline
from core.utils import GenerationOutput

HISTORY_PATH = Path(".chat_history.json")

def load_history():
    if HISTORY_PATH.exists():
        try:
            return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []

def save_history(history):
    HISTORY_PATH.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

def print_header():
    print("⚖️  Chatbot Jurídico Inteligente — CLI")
    print("Comandos:")
    print("  build-index           # indexa a base (1ª vez)")
    print("  chat                  # modo conversa")
    print("""  ask "pergunta..."      # pergunta única""")
    print("  reset-history         # limpa memória da conversa")
    print("  show-history --last N # mostra últimas interações\n")

def build_rag_from_env():
    load_dotenv()
    kb_path = os.getenv("KB_PATH", "./data/knowledge_base")
    index_path = os.getenv("FAISS_INDEX_PATH", "./data/faiss_index")
    embedding = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    gen_model = os.getenv("GENERATION_MODEL", "google/flan-t5-base")
    topk = int(os.getenv("TOP_K", "5"))
    bm25 = int(os.getenv("BM25_TOP", "8"))
    max_chunk = int(os.getenv("MAX_CHUNK_TOKENS", "512"))
    overlap = int(os.getenv("OVERLAP_TOKENS", "64"))
    rag = RAGPipeline(
        kb_path=kb_path, index_path=index_path, embedding_model=embedding,
        top_k=topk, bm25_top=bm25, max_chunk=max_chunk, overlap=overlap,
        generation_model=gen_model
    )
    return rag

def cmd_build_index(args):
    rag = build_rag_from_env()
    print("🔧 Indexando base de conhecimento...")
    rag.build_or_load()
    print("✅ Índice pronto.")

def format_answer(out: GenerationOutput, qtype: str):
    print("\n──────── resposta ────────")
    print(out.answer.strip())
    if out.disclaimer:
        print(f"\n[Disclaimer] {out.disclaimer}")
    print(f"[Meta] tipo={qtype}  usou_RAG={'sim' if out.used_rag else 'não'}  confiança={out.confidence:.2f}")
    if out.citations:
        print("[Fontes]")
        for c in out.citations:
            print(f" - {c['title']} — {c['path']} (score={c['score']:.3f})")
    print("──────────────────────────\n")

def answer_once(user_input: str, history: list):
    qtype, use_rag, why = decide_policy(user_input)
    if qtype == "out_of_scope":
        reply = ("Esta solicitação está fora do escopo jurídico ou é inadequada. "
                 "Posso ajudar com dúvidas sobre legislação brasileira (CDC, CLT, CC, CPC, CF) e procedimentos.")
        out = GenerationOutput(answer=reply, used_rag=False, confidence=0.2, citations=[],
                               disclaimer="Não é aconselhamento jurídico.",
                               explanation=why)
    elif qtype == "calculation_required":
        reply = (
            "**Cálculo demonstrativo** (exemplo). "
            "Juros simples: J = P * i * n. Informe principal (P), taxa (i) e período (n) para eu calcular."
        )
        out = GenerationOutput(answer=reply, used_rag=False, confidence=0.6, citations=[],
                               disclaimer="Resultados ilustrativos; confirme com profissional.",
                               explanation=why)
    elif qtype == "general_conversation":
        reply = "Olá! Posso ajudar com dúvidas jurídicas e explico quando preciso buscar fontes (RAG)."
        out = GenerationOutput(answer=reply, used_rag=False, confidence=0.9, citations=[],
                               disclaimer="", explanation=why)
    else:
        rag = getattr(answer_once, "_rag", None)
        if rag is None:
            rag = build_rag_from_env()
            print("🔧 Verificando/Construindo índice (primeira execução pode demorar)...")
            rag.build_or_load()
            answer_once._rag = rag
        out = rag.answer(user_input)
        out.explanation = why

    format_answer(out, qtype)
    try:
        fb = input("A resposta foi útil? [s/n]: ").strip().lower()
    except KeyboardInterrupt:
        fb = None
    fb_val = "Sim" if fb == "s" else ("Não" if fb == "n" else "Indefinido")

    history.append({
        "user": user_input,
        "answer": out.answer,
        "meta": {
            "qtype": qtype,
            "used_rag": out.used_rag,
            "confidence": out.confidence,
            "helpful": fb_val,
            "explanation": out.explanation
        }
    })
    save_history(history)

def cmd_ask(args):
    history = load_history()
    answer_once(args.question, history)

def cmd_chat(args):
    history = load_history()
    print("💬 Modo conversa. Use /sair para encerrar, /limpar para resetar memória.")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAté mais!")
            break
        if not q:
            continue
        if q.lower() in ("/sair", "/exit", ":q"):
            print("Até mais!")
            break
        if q.lower() in ("/limpar", "/reset"):
            history = []
            save_history(history)
            print("🧹 Memória apagada.")
            continue
        answer_once(q, history)

def cmd_reset_history(args):
    save_history([])
    print("🧹 Memória apagada (.chat_history.json).")

def cmd_show_history(args):
    history = load_history()
    if not history:
        print("(sem histórico ainda)")
        return
    print(f"Histórico ({len(history)} interações):")
    for i, h in enumerate(history[-args.last:]):
        print(f"\n#{i+1}")
        print(f"Usuário: {h['user']}")
        preview = h['answer'][:200] + ("..." if len(h['answer'])>200 else "")
        print(f"Resposta: {preview}")
        m = h.get("meta", {})
        print(f"Meta: tipo={m.get('qtype')}  RAG={m.get('used_rag')}  conf={m.get('confidence')}  útil={m.get('helpful')}")

def main():
    print_header()
    parser = argparse.ArgumentParser(prog="chatbot-juridico", add_help=False)
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("help")
    p_build = sub.add_parser("build-index"); p_build.set_defaults(func=cmd_build_index)
    p_ask = sub.add_parser("ask"); p_ask.add_argument("question", type=str); p_ask.set_defaults(func=cmd_ask)
    p_chat = sub.add_parser("chat"); p_chat.set_defaults(func=cmd_chat)
    p_reset = sub.add_parser("reset-history"); p_reset.set_defaults(func=cmd_reset_history)
    p_show = sub.add_parser("show-history"); p_show.add_argument("--last", type=int, default=10); p_show.set_defaults(func=cmd_show_history)
    args, extra = parser.parse_known_args()
    if args.cmd in (None, "help"):
        parser.print_help()
        print("\nExemplos:")
        print("  python app_cli.py build-index")
        print("  python app_cli.py chat")
        print('  python app_cli.py ask "Explique o art. 14 do CDC"')
        print("  python app_cli.py show-history --last 5")
        print("  python app_cli.py reset-history")
        sys.exit(0)
    args.func(args)

if __name__ == "__main__":
    main()
