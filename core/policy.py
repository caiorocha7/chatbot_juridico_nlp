from .classifier import classify, QueryType

def decide_policy(user_input: str) -> tuple[QueryType, bool, str]:
    qtype = classify(user_input)
    if qtype == "rag_required":
        return qtype, True, "A pergunta cita legislação/necessita de base jurídica; ativando RAG."
    if qtype == "calculation_required":
        return qtype, False, "Trata-se de cálculo jurídico/procedimental; responderei sem RAG e mostrarei a fórmula."
    if qtype == "general_conversation":
        return qtype, False, "Conversa geral; não há necessidade de busca em base."
    return qtype, False, "Fora do escopo jurídico; emitindo disclaimer e orientações."
