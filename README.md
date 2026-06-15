# vdbms-comparison

Środowisko eksperymentalne do porównania trzech systemów wektorowych baz danych:
**Milvus**, **Qdrant** i **Redis Vector Search**.

Projekt obejmuje automatyczny benchmark wyszukiwania wektorowego oraz prosty backend RAG w FastAPI do ręcznego sprawdzania wyników.

## Wymagania

| Narzędzie | Minimalna wersja |
|-----------|------------------|
| Docker + Docker Compose | 24.x / Compose v2 |
| Python | 3.11+ |
| Node.js | 20+ |

## Instalacja

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
```

Na Linuksie i macOS aktywacja środowiska to `source .venv/bin/activate`.
Plik `.env` jest potrzebny głównie dla etapów LLM (`OPENAI_API_KEY`).

## Bazy Danych

Każda baza ma osobny plik Docker Compose:

```bash
docker compose -f docker/docker-compose.qdrant.yml up -d
docker compose -f docker/docker-compose.redis.yml up -d
docker compose -f docker/docker-compose.milvus.yml up -d
```

Stan kontenerów:

```bash
docker compose -f docker/docker-compose.qdrant.yml ps
docker compose -f docker/docker-compose.redis.yml ps
docker compose -f docker/docker-compose.milvus.yml ps
```

## Dane I Embeddingi

Projekt obsługuje dwa źródła chunków. Dla własnych plików tekstowych umieść `.txt` w `data/raw/` i uruchom:

```bash
python scripts/prepare_data.py --raw-dir data/raw --output data/processed/chunks.jsonl
```

Dla polskiej Wikipedii użyj dumpa `plwiki-latest-pages-articles.xml.bz2` i parsera strumieniowego:

```bash
python scripts/parse_wikipedia.py --max-chunks 10000 --output data/processed/chunks_10k.jsonl
python scripts/parse_wikipedia.py --max-chunks 100000 --output data/processed/chunks_100k.jsonl
```

Embeddingi dokumentów są zapisywane osobno w Parquet:

```bash
python scripts/generate_embeddings.py --input data/processed/chunks_10k.jsonl --output data/embeddings/documents_10k.parquet --mode mock
python scripts/generate_embeddings.py --input data/processed/chunks_10k.jsonl --output data/embeddings/documents_10k.parquet --mode real --model <model-name>
```

Tryb `mock` służy do testów infrastruktury. Do oceny jakości używaj `real` i tego samego wymiaru embeddingów we wszystkich bazach.

## Zapytania Testowe

Zapytania są generowane oddzielnie od embeddingów dokumentów:

```bash
python scripts/generate_queries.py --input data/processed/chunks_10k.jsonl --output data/queries/queries.jsonl --n 1000
python scripts/generate_queries_j2.py --input data/processed/chunks_10k.jsonl --output data/queries/queries_j2.jsonl --n 200
python scripts/generate_queries_j4.py --input data/processed/chunks_10k.jsonl --output data/queries/queries_j4.jsonl --n 50
```

`generate_queries.py` tworzy bazowy zestaw z fragmentów chunków. `generate_queries_j2.py` używa LLM do pytań semantycznych i wymaga `OPENAI_API_KEY`. `generate_queries_j4.py` zbiera pytania ręcznie w trybie interaktywnym; obsługuje też `--resume` oraz `--embed-only`.

Po przygotowaniu zapytań wygeneruj ground truth:

```bash
python scripts/generate_ground_truth.py --embeddings data/embeddings/documents_10k.parquet --queries data/queries/queries.jsonl --gt-dir data/ground_truth/10k
python scripts/generate_ground_truth.py --embeddings data/embeddings/documents_10k.parquet --queries data/queries/queries_j2.jsonl --gt-dir data/ground_truth/10k_j2
```

## Import Danych

```bash
python scripts/import_data.py --db qdrant --size 10000 --records data/embeddings/documents_10k.parquet
python scripts/import_data.py --db milvus --size 10000 --records data/embeddings/documents_10k.parquet
python scripts/import_data.py --db redis --size 10000 --records data/embeddings/documents_10k.parquet
```

Metryki importu trafiają do `results/raw/import_<db>.jsonl`. Parametr `--volume-path` pozwala dopisać pomiar rozmiaru wolumenu bazy.

## Benchmark

```bash
python scripts/run_search_benchmark.py --db qdrant --size 10000 --top-k 10 --concurrency 1 --filter false
python scripts/run_search_benchmark.py --db qdrant --size 10000 --top-k 10 --concurrency 10 --filter true
python scripts/run_search_benchmark.py --db milvus --size 10000 --top-k 5 --concurrency 50 --filter false
python scripts/run_search_benchmark.py --db redis --size 10000 --top-k 20 --concurrency 10 --filter true
```

Wyniki per-query są zapisywane w `results/raw/search_*.jsonl`.

Agregacja:

```bash
python scripts/aggregate_results.py
```

Ocena jakości:

```bash
python scripts/run_quality_eval.py --ground-truth-geometry data/ground_truth/10k/geometry.jsonl --ground-truth-semantic data/ground_truth/10k/semantic.jsonl --output results/aggregated/quality_metrics.csv
python scripts/run_retrieval_judge.py --queries data/queries/queries_j4_good.jsonl --chunks data/processed/chunks_10k.jsonl
python scripts/run_rag_eval.py --db qdrant --size 10000 --top-k 5 --queries data/queries/queries_j4_good.jsonl
```

Pełny orkiestrator eksperymentu:

```bash
python scripts/run_experiments.py
python scripts/run_experiments.py --sizes 10000 --dbs qdrant --skip-llm
python scripts/run_experiments.py --dry-run
```

## Aplikacja RAG

Backend:

```bash
cd app/backend
uvicorn main:app --reload --port 8000
```

Endpointy:

- `GET http://localhost:8000/health`
- `POST http://localhost:8000/search`
- `POST http://localhost:8000/ask`

Frontend, jeśli jest obecny w workspace:

```bash
cd app/frontend
npm install
npm run dev
```

## Testy

```bash
pytest tests/ -m "not integration" -v
pytest tests/ -m integration -v
```

Testy integracyjne wymagają działających kontenerów baz danych.

## Najczęstsze Problemy

Milvus Standalone wymaga zwykle co najmniej 8 GB RAM. Jeśli Redis nie zna `FT.CREATE`, używany obraz powinien być `redis/redis-stack-server`. Wymiar wektorów w `config/experiment.yaml` musi pasować do modelu embeddingów i schematów baz.

## Struktura Repozytorium

```text
.
├── app/backend/                 FastAPI API dla wyszukiwania i RAG
├── config/                      Konfiguracje eksperymentu, baz, indeksów i RAG
├── data/                        Dane surowe, chunki, embeddingi, zapytania i ground truth
├── docker/                      Pliki Docker Compose dla Milvus, Qdrant i Redis
├── results/                     Wyniki raw JSONL oraz agregaty CSV
├── scripts/                     Skrypty CLI do pipeline'u eksperymentalnego
├── src/vectordb_benchmark/      Biblioteka benchmarku, adaptery baz, RAG i ewaluacja
├── tests/                       Testy pytest
├── pyproject.toml
└── requirements.txt
```

## Skrypty Używane Do Generowania Testowych Zapytań

- `scripts/generate_queries.py` — bazowe zapytania generowane z losowo próbkowanych chunków.
- `scripts/generate_queries_j2.py` — zapytania LLM dla J2, używane do oceny semantycznej precyzji.
- `scripts/generate_queries_j4.py` — ręcznie wpisywane zapytania dla J4/J5, z trybem wznawiania i osobnym embeddingowaniem draftu.
