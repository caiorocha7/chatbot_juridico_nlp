from typing import Literal
import re

QueryType = Literal["rag_required", "general_conversation", "calculation_required", "out_of_scope"]

_GREET = re.compile(r"\b(oi|olá|bom dia|boa tarde|boa noite|hello|hi)\b", re.I)
_CALC = re.compile(r"\b(juros|multa|cálcul|correção monetária|prazo|dias úteis|indeniza)\w*\b", re.I)
_LAW = re.compile(r"\b(art\.?|artigo|lei|código|constituiç|CLT|CDC|CC|CPC|CF)\b", re.I)

def classify(text: str) -> QueryType:
    t = text.strip()
    if not t:
        return "general_conversation"
    if _GREET.search(t):
        return "general_conversation"
    if _CALC.search(t):
        return "calculation_required"
    if _LAW.search(t):
        return "rag_required"
    if len(t) < 6:
        return "general_conversation"
    return "rag_required"
