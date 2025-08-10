# app.py

import os
import time
import json
import asyncio
import random
from collections import defaultdict
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tiktoken
import hashlib

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.schema import SystemMessage, HumanMessage
from langchain.retrievers import BM25Retriever
from openai import OpenAI, RateLimitError

from create_database import generate_data_store

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHROMA_PATH = "chroma"
RELEVANCE_THRESHOLD = 0.7
TOP_K = int(os.getenv("TOP_K", 5))
PRICE_PER_1K = float(os.getenv("PRICE_PER_1K", 0.0015))
RATE_LIMIT = int(os.getenv("RATE_LIMIT", 60))

PROMPT_TEMPLATE = """
Answer the question based only on the following context with inline references like [1], [2]:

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

def rate_limited(ip: str) -> bool:
    now = time.time()
    request_counts[ip] = [t for t in request_counts[ip] if now - t < 60]
    if len(request_counts[ip]) >= RATE_LIMIT:
        return True
    request_counts[ip].append(now)
    return False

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

@app.post("/ask")
async def ask(request: Request):
    if rate_limited(request.client.host):
        return JSONResponse({"error": "Rate limit exceeded"}, status_code=429)

    data = await request.json()
    question = data.get("question")
    max_tokens = data.get("max_tokens", 300)
    budget_dollars = data.get("budget", 0.01)

    if not question:
        return JSONResponse({"error": "Missing 'question' field"}, status_code=400)

    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    results = db.similarity_search_with_relevance_scores(question, k=TOP_K)
    filtered = [(doc, score) for doc, score in results if score >= RELEVANCE_THRESHOLD]

    if not filtered:
        return JSONResponse({"answer": "No relevant context found.", "citations": [], "usage": {}})

    context_chunks = []
    citations = []
    for i, (doc, _) in enumerate(filtered):
        context_chunks.append(f"[{i+1}] {doc.page_content}")
        citations.append(doc.metadata)

    context_text = "\n\n".join(context_chunks)
    enc = tiktoken.encoding_for_model("gpt-3.5-turbo")
    input_tokens = len(enc.encode(question)) + len(enc.encode(context_text))
    input_cost = (input_tokens / 1000) * PRICE_PER_1K

    if input_cost >= budget_dollars:
        return JSONResponse({"error": "Input cost exceeds budget", "input_tokens": input_tokens, "cost": input_cost}, status_code=400)

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt_text = prompt_template.format(context=context_text, question=question)

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt_text},
    ]

    client = OpenAI(api_key=OPENAI_API_KEY)

    def sync_stream_with_backoff():
        retries = 0
        while retries < 5:
            try:
                return client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=messages,
                    max_tokens=max_tokens,
                    stream=True,
                )
            except RateLimitError:
                backoff = 2 ** retries + random.uniform(0, 1)
                time.sleep(backoff)
                retries += 1
        raise Exception("Rate limit retries exceeded")

    start_time = time.time()

    async def event_generator():
        output_tokens = 0
        full_answer = ""
        try:
            for chunk in sync_stream_with_backoff():
                token = getattr(chunk.choices[0].delta, "content", None)
                if token:
                    output_tokens += len(enc.encode(token))
                    full_answer += token
                    total_cost = ((input_tokens + output_tokens) / 1000) * PRICE_PER_1K
                    if total_cost > budget_dollars:
                        yield f"data: [BUDGET_EXCEEDED] Total cost: ${total_cost:.4f}\n\n"
                        return
                    yield f"data: {token}\n\n"
                    await asyncio.sleep(0)

            usage_data = {
                "answer": full_answer,
                "citations": citations,
                "usage": {
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "cost_usd": round((input_tokens + output_tokens) / 1000 * PRICE_PER_1K, 6),
                    "latency_ms": int((time.time() - start_time) * 1000),
                },
            }
            print(json.dumps({"request_id": request.headers.get("X-Request-ID"), **usage_data}))
            yield f"data: [DONE] {json.dumps(usage_data)}\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")