# 🧠 Chatbot Jurídico Inteligente — CLI

**Projeto da disciplina de Pós-Graduação — iCEV**
**Tema:** Processamento de Linguagem Natural (NLP)
**Instituição:** Faculdade iCEV — Pós-Graduação em Inteligência Artificial

---

## 👥 Autores

* **Caio Vinicius Carvalho da Rocha**
* **João Gabriel Bento Melo de Miranda**
* **José Lucas Vasconcelos de Lucena**

---

## 📘 Descrição do Projeto

O **Chatbot Jurídico Inteligente (CLI)** é uma aplicação de linha de comando desenvolvida com foco em **Processamento de Linguagem Natural (NLP)** para responder perguntas sobre **legislação, normas e jurisprudência** de forma contextualizada.

Este projeto já inclui **diversos documentos jurídicos oficiais** no diretório `knowledge_base/`, como:

* Código Civil (Lei 10.406/2002)
* Código de Defesa do Consumidor (CDC)
* Código de Processo Civil
* Código de Processo Penal
* Código de Trânsito Brasileiro
* Código Eleitoral
* Constituição Federal de 1988
* Estatuto da Criança e do Adolescente
* Estatuto da Pessoa Idosa
* Estatuto da Cidade
* Lei das Eleições
* Lei das Sociedades Anônimas
* Lei de Drogas
* Lei de Improbidade Administrativa
* Lei de Licitações e Contratos
* Lei de Crimes Ambientais
* Lei de Falências e Recuperação Judicial
* Entre outras normas relevantes

Isso permite **testes práticos imediatos** com consultas jurídicas reais.

---

## 🚀 Como Usar

```bash
# 1️⃣ Crie e ative o ambiente virtual
python -m venv .venv && source .venv/bin/activate

# 2️⃣ Instale as dependências
pip install -r requirements.txt

# 3️⃣ Crie o arquivo de configuração
cp .env.example .env

# 4️⃣ Construa o índice vetorial (base RAG)
python app_cli.py build-index

# 5️⃣ Inicie o modo de conversa (chat interativo)
python app_cli.py chat

# 6️⃣ Faça uma pergunta direta
python app_cli.py ask "Explique o art. 14 do CDC"
```

---

## 🧩 Estrutura de Pastas

```
📦 chatbot_juridico_cli_clean/
├── core/                  # Código-fonte principal (RAG, gerador, classificador)
├── data/
│   ├── knowledge_base/    # 🗂️ Documentos jurídicos (já preenchido com leis e estatutos)
│   ├── datasets/          # Conjuntos de avaliação (opcional)
│   └── faiss_index/       # Índice vetorial gerado
├── evaluation/            # Scripts e métricas de avaliação (esqueleto)
├── tests/                 # Testes unitários (esqueleto)
├── app_cli.py             # CLI principal (interface de linha de comando)
├── requirements.txt       # Dependências do projeto
├── .env.example           # Exemplo de configuração
└── README.md              # Este arquivo
```

---

## 🧠 Tecnologias e Conceitos Envolvidos

* 🐍 **Python 3.11+**
* 🔍 **Retrieval-Augmented Generation (RAG)**
* 📚 **Embeddings vetoriais**
* 🤖 **Modelos de linguagem (LLMs)**
* ⚙️ **Fast retrieval e indexação local**
* 💬 **Interface CLI limpa e modular**

---

## 🧪 Próximos Passos

* Implementar embeddings (Hugging Face / OpenAI)
* Adicionar cache local (FAISS, Chroma ou LanceDB)
* Treinar classificador para tipos de documentos
* Desenvolver interface web opcional

---

## 📄 Licença

Uso **acadêmico e experimental** — livre para fins educacionais.
© 2025 — *Pós-Graduação iCEV — NLP / IA Aplicada*
