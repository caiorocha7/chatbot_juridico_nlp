from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from .utils import GenerationOutput
import torch

def build_prompt(query: str, contexts: list[str]) -> str:
    joined = "\n\n".join([f"[Fonte {i+1}] {c}" for i, c in enumerate(contexts)])
    return (
        "Você é um assistente jurídico em PT-BR. Responda **somente** com base nas fontes a seguir; "
        "cite as fontes entre parênteses (Fonte 1, 2, ...). Se não houver base suficiente, diga isso claramente.\n\n"
        f"Pergunta: {query}\n\n"
        f"Fontes:\n{joined}\n\nResposta:"
    )

class Generator:
    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # FP16 quando tiver CUDA ajuda na velocidade/memória
        dtype = torch.float16 if self.device == "cuda" else None
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device)

    @torch.inference_mode()
    def generate(self, query: str, contexts: list[str], max_new_tokens=512) -> str:
        prompt = build_prompt(query, contexts)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False  # pode ligar amostragem se quiser respostas mais criativas
        )
        return self.tokenizer.decode(out[0], skip_special_tokens=True)
