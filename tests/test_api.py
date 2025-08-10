import sys
import os
import pytest
import shutil
import asyncio
from fastapi.testclient import TestClient

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app import app

client = TestClient(app)

@pytest.fixture(autouse=True)
def clear_chroma():
    if os.path.exists("chroma"):
        shutil.rmtree("chroma")
    yield
    if os.path.exists("chroma"):
        shutil.rmtree("chroma")

def test_ingest_no_files():
    response = client.post("/ingest")
    assert response.status_code == 200
    data = response.json()
    assert "docs" in data and data["docs"] >= 0
    assert "chunks" in data and data["chunks"] >= 0
    assert "est_tokens" in data and data["est_tokens"] >= 0

def test_ask_missing_question():
    response = client.post("/ask", json={})
    assert response.status_code == 400
    assert response.json()["error"] == "Missing 'question' field"

def test_ask_off_topic_question():
    response = client.post("/ask", json={"question": "asdasdasd qweqwe123"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data

@pytest.mark.asyncio

def test_ask_stream_and_done():
    response = client.post("/ask", json={"question": "What is space?", "max_tokens": 100, "budget": 0.05})
    assert response.status_code == 200

    full_answer = ""
    for line in response.iter_lines():
        # Иногда line — bytes, декодируем в str
        line = line.decode("utf-8") if isinstance(line, bytes) else line

        if line.startswith("data: [DONE]"):
            # Проверяем, что в финальном сообщении есть цитаты и usage
            assert "citations" in line
            assert "usage" in line
            break
        elif line.startswith("data: [ERROR]"):
            pytest.fail(f"Error in stream: {line}")
        else:
            # Добавляем полученные токены в ответ
            full_answer += line.replace("data: ", "")

    assert len(full_answer) > 0
@pytest.mark.asyncio
async def test_parallel_asks():
    questions = [f"What is space? #{i}" for i in range(5)]

    async def ask(q):
        response = client.post("/ask", json={"question": q, "max_tokens": 100, "budget": 0.05})
        assert response.status_code == 200
        return response

    tasks = [asyncio.create_task(ask(q)) for q in questions]
    results = await asyncio.gather(*tasks)
    assert len(results) == 5
