from core.classifier import classify

def test_greeting():
    assert classify("olá, tudo bem?") == "general_conversation"

def test_law():
    assert classify("Cite o art. 14 do CDC") == "rag_required"
