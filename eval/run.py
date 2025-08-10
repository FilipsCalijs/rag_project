import argparse
import asyncio
import aiohttp
import json
import time
from typing import List, Dict

EVAL_FILE = "eval/golden.jsonl"
REPORT_FILE = "eval/report.json"

# Простая метрика схожести - jaccard similarity по словам (для демонстрации)
def jaccard_similarity(a: str, b: str) -> float:
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    inter = set_a.intersection(set_b)
    union = set_a.union(set_b)
    return len(inter) / len(union) if union else 0.0

async def ask_question(session, url, question, max_tokens=300, budget=0.02):
    payload = {
        "question": question,
        "max_tokens": max_tokens,
        "budget": budget
    }
    headers = {"Content-Type": "application/json"}
    async with session.post(f"{url}/ask", json=payload, headers=headers) as resp:
        if resp.status != 200:
            text = await resp.text()
            return None, None, f"Error {resp.status}: {text}"
        answer = ""
        citations = []
        usage = {}
        async for line in resp.content:
            line = line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            content = line[len("data:"):].strip()
            if content.startswith("[DONE]"):
                meta = content[len("[DONE]"):].strip()
                if meta:
                    meta_json = json.loads(meta)
                    citations = meta_json.get("citations", [])
                    usage = meta_json.get("usage", {})
                break
            elif content.startswith("[ERROR]"):
                return None, None, content
            else:
                answer += content
        return answer, citations, usage

async def main(host: str):
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        tests = [json.loads(line) for line in f.readlines() if line.strip()]

    async with aiohttp.ClientSession() as session:
        results = []
        total_latency = 0.0
        total_cost = 0.0
        for test in tests:
            question = test["question"]
            reference = test["answer"]
            start = time.time()
            answer, citations, usage = await ask_question(session, host, question)
            latency = time.time() - start
            total_latency += latency

            if answer is None:
                results.append({
                    "question": question,
                    "error": usage or "No answer",
                })
                continue

            similarity = jaccard_similarity(answer, reference)
            has_citation = len(citations) > 0
            cost = usage.get("cost_usd", 0.0)
            total_cost += cost

            results.append({
                "question": question,
                "similarity": similarity,
                "has_citation": has_citation,
                "latency": latency,
                "cost": cost,
                "answer": answer,
                "citations": citations,
            })

        avg_latency = total_latency / len(results) if results else 0
        avg_cost = total_cost / len(results) if results else 0

        report = {
            "results": results,
            "avg_latency_sec": avg_latency,
            "avg_cost_usd": avg_cost,
            "total_tests": len(results)
        }

        with open(REPORT_FILE, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"Evaluation complete. Report saved to {REPORT_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate QA service")
    parser.add_argument("--host", type=str, required=True, help="Base URL of QA service, e.g. http://localhost:8000")
    args = parser.parse_args()
    asyncio.run(main(args.host))
