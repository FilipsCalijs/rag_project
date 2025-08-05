import os
import time
import asyncio
import random
from collections import defaultdict
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tiktoken

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.schema import SystemMessage, HumanMessage
from openai import OpenAI, RateLimitError

from create_database import generate_data_store

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

CHROMA_PATH = "chroma"
RELEVANCE_THRESHOLD = 0.7
TOP_K = 5
PRICE_PER_1K = 0.0015  # Adjust price per 1k tokens (GPT-3.5 Turbo approx)
RATE_LIMIT = 60  # requests per minute

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

request_counts = defaultdict(list)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(None)):
    path = "docs"
    if files:
        os.makedirs("temp_upload", exist_ok=True)
        path = "temp_upload"
        for file in files:
            with open(os.path.join(path, file.filename), "wb") as f:
                f.write(await file.read())

    docs, chunks, est_tokens = generate_data_store(path)
    return {"docs": docs, "chunks": chunks, "est_tokens": est_tokens}

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import SystemMessage, HumanMessage
from langchain.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOpenAI

app = FastAPI()

CHROMA_PATH = "chroma"
RELEVANCE_THRESHOLD = 0.7
TOP_K = 5
PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

@app.post("/ask")
async def ask(request: Request):
    data = await request.json()
    question = data.get("question")
    max_tokens = data.get("max_tokens", 300)

    if not question:
        raise HTTPException(status_code=400, detail="Missing 'question' field")

    # Инициализация эмбеддингов и базы
    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Поиск похожих документов
    results = db.similarity_search_with_relevance_scores(question, k=TOP_K)

    # Фильтруем по релевантности
    filtered = [(doc, score) for doc, score in results if score >= RELEVANCE_THRESHOLD]

    if not filtered:
        return JSONResponse(content={"answer": "No relevant context found.", "citations": [], "usage": {}})

    # Формируем контекст
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in filtered])

    # Формируем подсказку
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt_text = prompt_template.format(context=context_text, question=question)

    system_message = SystemMessage(content="You are a helpful assistant. Please answer the question in maximum 200 words.")
    human_message = HumanMessage(content=prompt_text)

    # Вызов модели
    model = ChatOpenAI(temperature=0, max_tokens=max_tokens)
    response = model([system_message, human_message])
    answer_text = response.content

    # Формируем список источников
    citations = [
        {"source": doc.metadata.get("source", "unknown"), "score": score}
        for doc, score in filtered
    ]

    return {
        "answer": answer_text,
        "citations": citations,
        "usage": {
            "retrieved_docs": len(filtered),
            "max_tokens": max_tokens,
        },
    }
