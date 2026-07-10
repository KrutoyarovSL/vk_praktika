import json
import pickle
import uuid

import torch

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import word_tokenize

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

IN_PATH = str(DATA_DIR / "arxiv_corpus.jsonl")
QDRANT_PATH = str(DATA_DIR / "qdrant_storage")
BM25_PATH = str(DATA_DIR / "bm25_index.pkl")
DOCS_META_PATH = str(DATA_DIR / "docs_meta.jsonl")
COLLECTION_NAME = "arxiv_docs"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 128


def load_docs(path: str) -> list[dict]:
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = f"{row['title']}\n\n{row['abstract']}"
            docs.append(
                {
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, row["id"])),
                    "arxiv_id": row["id"],
                    "title": row["title"],
                    "text": text,
                    "url": row["url"],
                    "category": row["category"],
                }
            )
    return docs


def build_bm25(docs: list[dict]):
    print("Токенизация корпуса для BM25...")
    tokenized_corpus = [word_tokenize(d["text"].lower()) for d in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(
            {
                "bm25": bm25,
                "doc_ids": [d["id"] for d in docs],
            },
            f,
        )
    print(f"BM25-индекс сохранён в {BM25_PATH}")


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_qdrant(docs: list[dict]):
    device = get_device()
    print(f"Загрузка эмбеддера {EMBED_MODEL_NAME} (device={device})...")
    model = SentenceTransformer(EMBED_MODEL_NAME, device=device)
    dim = model.get_embedding_dimension()

    client = QdrantClient(path=QDRANT_PATH)
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    print("Счёт эмбеддингов и загрузка в Qdrant...")
    for i in range(0, len(docs), BATCH_SIZE):
        batch = docs[i : i + BATCH_SIZE]
        texts = [d["text"] for d in batch]
        vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

        points = [
            PointStruct(
                id=d["id"],
                vector=vec.tolist(),
                payload={
                    "arxiv_id": d["arxiv_id"],
                    "title": d["title"],
                    "text": d["text"],
                    "url": d["url"],
                    "category": d["category"],
                },
            )
            for d, vec in zip(batch, vectors)
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"  {min(i + BATCH_SIZE, len(docs))}/{len(docs)}")

    client.close()
    print(f"Qdrant-индекс сохранён в {QDRANT_PATH}")


def save_docs_meta(docs: list[dict]):
    with open(DOCS_META_PATH, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    docs = load_docs(IN_PATH)
    print(f"Загружено {len(docs)} документов")

    save_docs_meta(docs)
    build_bm25(docs)
    build_qdrant(docs)

    print("Готово.")
