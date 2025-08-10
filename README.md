# Mini RAG Q&A System with FastAPI

A small FastAPI-based Retrieval-Augmented Generation (RAG) service that answers questions about a small set of local documents using OpenAI API, with token streaming, cost budget guardrails, and source citation.

---

## 🧩 Features

- 📄 Ingests and splits local documents (up to 2MB total)
- 🤖 Uses OpenAI for embeddings and answer generation
- 🧠 Hybrid retrieval with Chroma vector store
- 💬 Streaming responses using Server-Sent Events (SSE)
- 💸 Cost guardrails: enforce budget per request
- 📚 Source citation in answers

---

## ⚙️ Requirements

- Python 3.10+
- OpenAI API key (`OPENAI_API_KEY` in `.env`)
- Dependencies listed in `requirements.txt`

---

## 📦 Setup

```bash
git clone https://github.com/yourname/langchain-rag-tutorial.git
cd langchain-rag-tutorial
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
pip install -r requirements.txt
rm -rf chroma chunk_hashes.json       


uvicorn app:app --reload
curl -X POST http://localhost:8000/ingest


curl -N -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question":"What is space?", "max_tokens":100, "budget_usd":0.01}'
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{}'

# {"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"answer":"No relevant context found.","citations":[],"usage":{}}{"error":"Rate limit exceeded"}{"error":"Rate limit exceeded"}%  

make test

make eval

docker build -t my-rag-app .                   
docker run -p 8000:8000 my-rag-app
