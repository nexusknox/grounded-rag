# grounded-rag

Document Q&A that answers only from your documents, cites the passages it used, refuses
when the documents don't contain the answer, and measures its own accuracy on every
change.

**Status:** under construction. Feature 1 of 8 (project scaffold and database
migrations) is done; the rest is listed below as it is built.

## Design in one paragraph

Documents are split into chunks and stored in PostgreSQL with pgvector. A question is
answered by hybrid retrieval (vector similarity plus PostgreSQL full-text search). By
default, answers are **extractive**: they are built from sentences in the retrieved
passages, each with a citation, so every word can be traced to a source. An optional
LLM mode sits behind the same interface, with a validator that rejects answers whose
citations don't match the retrieved text. An evaluation suite with known answers runs
in CI and fails the build if retrieval quality drops.

## Plan

| # | Feature | Status |
|:--|:--|:--|
| 1 | Scaffold: package, CI against a real pgvector database, migrations | Done |
| 2 | Ingestion: PDF, DOCX (headings, lists, tables kept) and Markdown; duplicate detection | Planned |
| 3 | Heading-aware chunking with source, section and page metadata | Planned |
| 4 | Embeddings behind a provider interface (local open model by default; no API key) | Planned |
| 5 | Hybrid retrieval: pgvector HNSW + full-text search, merged by reciprocal-rank fusion | Planned |
| 6 | Grounded answers: citations, refusal, defences against instructions hidden in documents | Planned |
| 7 | Evaluation suite in CI: recall@k, MRR, groundedness, refusal accuracy | Planned |
| 8 | API, React/TypeScript UI, documentation | Planned |

## What is built so far

- **Migrations** (`src/grounded_rag/migrations.py`, SQL in `src/grounded_rag/sql/`):
    - Files are applied in number order, once each.
    - Each file is committed together with its record in `schema_migrations`.
    - A PostgreSQL advisory lock stops two instances from migrating at the same time.
    - Startup is refused if an applied file was edited, or if the database is ahead of the code.
- **Health endpoints:**
    - `/health/live` checks only that the process is up.
    - `/health/ready` returns 503 with a reason (`database_unreachable`, `pgvector_missing` or `migrations_pending`). The reason never includes connection details.

## Development

Needs Python 3.11+ and Docker.

```bash
docker compose up -d db
export DATABASE_URL=postgresql://rag:rag@localhost:5432/rag
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

Each test creates its own empty database on that server and drops it afterwards.

CI and Compose use the `pgvector/pgvector:0.8.2-pg16` image. Development was also
checked against Ubuntu's pgvector 0.6.0 package, so only features available in both are
used (the `vector` type, cosine distance, HNSW indexes).

## License

MIT
