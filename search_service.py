import json
import os
import pickle
import re

import nltk
import torch
import uvicorn
from deep_translator import GoogleTranslator
from dotenv import load_dotenv
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from groq import Groq
from nltk.tokenize import word_tokenize
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
STATIC_DIR = PROJECT_ROOT / "static"

load_dotenv(PROJECT_ROOT / ".env")

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

BM25_PATH = str(DATA_DIR / "bm25_index.pkl")
DOCS_META_PATH = str(DATA_DIR / "docs_meta.jsonl")
QDRANT_PATH = str(DATA_DIR / "qdrant_storage")
COLLECTION_NAME = "arxiv_docs"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RRF_K = 60
CANDIDATES_PER_INDEX = 50
GROQ_MODEL = "llama-3.3-70b-versatile"

print("Загрузка docs_meta...")
docs_by_id: dict[str, dict] = {}
with open(DOCS_META_PATH, "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        docs_by_id[row["id"]] = row

print("Загрузка BM25...")
with open(BM25_PATH, "rb") as f:
    bm25_data = pickle.load(f)
bm25 = bm25_data["bm25"]
bm25_doc_ids = bm25_data["doc_ids"]

print("Загрузка Qdrant (embedded)...")
qdrant = QdrantClient(path=QDRANT_PATH)


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


_device = get_device()
print(f"Загрузка эмбеддера {EMBED_MODEL_NAME} (device={_device})...")
embedder = SentenceTransformer(EMBED_MODEL_NAME, device=_device)

groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

app = FastAPI(title="Arxiv Search")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")


def translate_to_english(query: str) -> str:
    if not CYRILLIC_RE.search(query):
        return query
    try:
        translated = GoogleTranslator(source="ru", target="en").translate(query)
        print(f"Перевод запроса: '{query}' -> '{translated}'")
        return translated
    except Exception as e:
        print(f"Не удалось перевести запрос, использую оригинал: {e}")
        return query


def bm25_search(query: str, top_k: int):
    tokens = word_tokenize(query.lower())
    scores = bm25.get_scores(tokens)
    pairs = list(zip(bm25_doc_ids, scores))
    ranked = sorted(pairs, key=lambda pair: pair[1], reverse=True)
    return ranked[:top_k]


def vector_search(query: str, top_k: int) -> list[tuple[str, float]]:
    vec = embedder.encode(query, normalize_embeddings=True).tolist()
    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME, query=vec, limit=top_k
    ).points
    return [(str(h.id), h.score) for h in hits]


def rrf_fuse(rankings: list[list[tuple[str, float]]], top_n: int) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


def run_search(query: str, top_n: int) -> list[dict]:
    query_en = translate_to_english(query)
    bm25_ranked = bm25_search(query_en, CANDIDATES_PER_INDEX)
    vec_ranked = vector_search(query_en, CANDIDATES_PER_INDEX)
    fused = rrf_fuse([bm25_ranked, vec_ranked], top_n)

    results = []
    for doc_id, score in fused:
        doc = docs_by_id[doc_id]
        snippet = doc["text"][:400].replace("\n", " ")
        results.append(
            {
                "score": round(score, 5),
                "title": doc["title"],
                "url": doc["url"],
                "category": doc["category"],
                "snippet": snippet,
            }
        )
    return results


RAG_SYSTEM_PROMPT = (
    "Отвечай только на основе документов, приложенных ниже. "
    "Если документы не отвечают на запрос пользователя — скажи об этом прямо, "
    "не придумывай ответ и не используй знания вне приложенных документов.\n\n"
    "Формат ответа: пиши весь ответ полностью на русском языке, включая пересказ "
    "содержания документов — не оставляй фразы или предложения на английском. "
    "Исключение — точные названия статей (title) и имена собственные из документов: "
    "их не переводи, оставляй как есть. Не смешивай русский и английский внутри одного "
    "предложения."
)


def run_ask(query: str, top_n: int) -> dict:
    results = run_search(query, top_n)

    context = "\n\n".join(
        f"[{i+1}] {r['title']}\n{r['snippet']}\n(источник: {r['url']})"
        for i, r in enumerate(results)
    )
    user_prompt = f"Документы:\n{context}\n\nВопрос пользователя: {query}"

    completion = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_completion_tokens=1024,
        stream=False,
    )
    answer = completion.choices[0].message.content

    return {"answer": answer, "sources": results}


@app.get("/search")
def search_endpoint(q: str = Query(...), top_n: int = Query(10)):
    return {"query": q, "results": run_search(q, top_n)}


@app.get("/ask")
def ask_endpoint(q: str = Query(...), top_n: int = Query(5)):
    return {"query": q, **run_ask(q, top_n)}


if __name__ == "__main__":
    print("Сервис запущен на http://127.0.0.1:8000 (Ctrl+C для остановки)")
    print("Пример: curl 'http://127.0.0.1:8000/search?q=reinforcement+learning'")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
