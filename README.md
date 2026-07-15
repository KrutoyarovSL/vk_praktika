# Поисковик по arXiv (кейс «Поисковик, RAG»)

ВИДЕО-ДЕМОНСТРАЦИЯ: https://drive.google.com/file/d/1Q0bGgbP7cgGiCiFSaCwklJwQMtEcE5w1/view?usp=sharing

Гибридный поисковый сервис по корпусу статей arXiv (категория `cs.CL`, ~7800 документов):
полнотекстовый поиск (BM25) + векторный поиск (HNSW через Qdrant), объединённые через
Reciprocal Rank Fusion, плюс RAG-суммаризация ответа через LLM.

## Архитектура

```
Клиент (браузер)
      │
      ▼
FastAPI (search_service.py)
      │
      ├── BM25 (rank_bm25, in-memory)
      ├── Qdrant (embedded, HNSW, cosine)
      └── Groq LLM (llama-3.3-70b-versatile) — только для /ask
```

- **Парсинг**: `src/parsing/parse_arxiv.py` — тянет метаданные статей (title, abstract, authors,
  категория, ссылка) через публичный arXiv API, без скачивания PDF.
- **Индексация**: `src/indexing/build_index.py` — строит BM25-индекс и векторный индекс
  (эмбеддер `BAAI/bge-small-en-v1.5`, HNSW в Qdrant, embedded-режим без отдельного сервера).
- **Сервис поиска**: `search_service.py` — FastAPI с эндпоинтами `/search` и `/ask`,
  плюс простой веб-интерфейс на `/`.

Запросы на русском автоматически переводятся на английский (`deep-translator` / Google
Translate, без API-ключа) перед поиском, так как корпус и эмбеддер англоязычные. Ответ `/ask`
модель формулирует полностью на русском.

## Структура проекта

```
vk_praktika/
├── .env                        # GROQ_API_KEY
├── requirements.txt
├── search_service.py           # FastAPI-сервис, запуск из корня
├── static/
│   └── index.html              # веб-интерфейс (поиск / RAG-режим)
├── data/
│   ├── arxiv_corpus.jsonl      # сырые метаданные статей (parse_arxiv.py)
│   ├── docs_meta.jsonl         # документы, синхронизированные между индексами
│   ├── bm25_index.pkl          # BM25-индекс
│   └── qdrant_storage/         # векторный индекс Qdrant (embedded)
└── src/
    ├── parsing/parse_arxiv.py
    ├── indexing/build_index.py
    └── db/                     # зарезервировано под реляционный слой (users/roles/audit)
```

## Установка

Требуется Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

В `.env` в корне проекта должен быть ключ Groq:
```
GROQ_API_KEY=...
```

## Запуск (по шагам, из корня проекта)

1. **Парсинг корпуса** (можно пропустить — `data/arxiv_corpus.jsonl` уже собран):
   ```bash
   python src/parsing/parse_arxiv.py
   ```

2. **Построение индексов** (разовая операция, пару минут на Apple Silicon / mps):
   ```bash
   python src/indexing/build_index.py
   ```

3. **Запуск сервиса поиска**:
   ```bash
   python search_service.py
   ```
   Сервис слушает `http://127.0.0.1:8000`. Остановка — Ctrl+C.

Веб-интерфейс: открой `http://127.0.0.1:8000/` — поле ввода запроса и переключатель между
режимами «Поиск документов» и «Спросить ИИ (RAG)».

## API

### `GET /search?q=<запрос>&top_n=10`
Гибридный поиск (BM25 + вектор, RRF). Возвращает top-N документов со score, title, url,
category, snippet.

```bash
curl "http://127.0.0.1:8000/search?q=reinforcement+learning+agents&top_n=5"
```

### `GET /ask?q=<запрос>&top_n=5`
RAG-ответ: находит top-N документов и просит LLM (Groq) ответить на вопрос пользователя
строго на основе найденных документов.

```bash
curl "http://127.0.0.1:8000/ask?q=последние+подходы+к+памяти+AI+агентов"
```

## Технологии

| Компонент          | Технология                          |
|--------------------|--------------------------------------|
| Полнотекстовый поиск | `rank_bm25` (BM25Okapi)             |
| Векторный поиск     | Qdrant (embedded, HNSW, cosine)     |
| Эмбеддинги          | `BAAI/bge-small-en-v1.5`            |
| Объединение результатов | Reciprocal Rank Fusion (k=60)   |
| LLM-суммаризация    | Groq API, `llama-3.3-70b-versatile` |
| Перевод запроса     | `deep-translator` (Google Translate)|
| Веб-сервис          | FastAPI + Uvicorn                   |
| Источник данных     | arXiv API, категория `cs.CL`, ~7800 документов |
