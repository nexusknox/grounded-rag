# grounded-rag

Document Q&A that answers only from your documents, cites the passages it used, refuses
when the documents don't contain the answer, and measures its own accuracy on every
change.

**Status:** under construction. Features 1–7 of 8 (scaffold, ingestion, chunking, embeddings, retrieval, grounded
answers, evaluation) are done;
the rest is listed below as it is built.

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
| 2 | Ingestion: PDF, DOCX (headings, lists, tables kept) and Markdown; duplicate detection | Done |
| 3 | Heading-aware chunking with source, section and page metadata | Done |
| 4 | Embeddings behind a provider interface (local open model by default; no API key) | Done |
| 5 | Hybrid retrieval: pgvector HNSW + full-text search, merged by reciprocal-rank fusion | Done |
| 6 | Grounded answers: citations, refusal, defences against instructions hidden in documents | Done |
| 7 | Evaluation suite in CI: recall@k, MRR, groundedness, refusal accuracy | Done |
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

- **Ingestion** (`src/grounded_rag/parse.py`, `src/grounded_rag/store.py`):
    - PDF, DOCX and Markdown/plain text become an ordered list of blocks: headings (with level), paragraphs, list items (with nesting depth) and tables. PDF blocks keep their page number.
    - The file type is detected from the content, not the file name.
    - Refused with a clear message: files over 20 MB, encrypted PDFs, PDFs over 500 pages, PDFs with no text layer (scans; OCR is out of scope), non-UTF-8 text, and ZIP files that are not Word documents.
    - DOCX safety: archives that expand past 100 MB are refused before parsing, and so is any XML part that declares a DTD. Word never writes one, and while python-docx does not resolve entities, testing showed it silently drops the text around them.
    - Duplicates are found by a SHA-256 hash of the parsed content (block kinds, levels and text), so the same document re-saved under a different name is stored once. The insert uses `ON CONFLICT`, so this holds when the same file is uploaded several times at once.
    - A document and its blocks are saved in one transaction: a failure leaves nothing behind.
- **Chunking** (`src/grounded_rag/chunk.py`, `src/grounded_rag/ingest.py`):
    - A chunk never crosses a heading. Each records its heading path (`Returns > Refunds`), the blocks it came from and its page range, so an answer can cite exactly where its text is.
    - Whole blocks are packed up to 180 words. Only a block too big on its own is split: prose at sentence boundaries, then word boundaries; tables by rows, repeating the header row in every part.
    - The heading path is prepended to the text that gets embedded, so a short passage keeps its topic.
    - Size is measured with the embedding model's own tokenizer (default budget: 256 tokens, heading path included), so every chunk fits the model exactly. Counting words would not be safe: identifiers, URLs and non-English text take several tokens per word, and a test shows a word-based limit overflowing on such text.
    - Property-based tests (Hypothesis) check, over random documents, that no chunk is over the limit, no word is lost, duplicated or reordered, and every chunk's heading path is correct.
    - Parsing, chunking and storage happen in one call (`ingest`), and the document, its blocks and its chunks are saved in one transaction.
- **Embeddings** (`src/grounded_rag/embed.py`):
    - Default: `BAAI/bge-small-en-v1.5` (384 dimensions), run locally on CPU through fastembed/ONNX Runtime. No API key; the model (about 67 MB) is downloaded on first use.
    - `EMBEDDER=hashing` selects a word-hashing embedder for offline development. It is **not semantic** (texts are close only if they share words) and is never the default; the test suite uses it so most tests need no download.
    - CI also runs the real model, with checks that a question finds the right passage without sharing its words, and that no chunk exceeds the model's 512-token input even for text full of IDs, URLs and non-English words.
    - Vectors are stored per chunk and per model. The database guarantees every vector of a model has that model's size (a foreign key to `embedding_models` plus a `vector_dims` check), so switching models needs no migration.
    - A document that is already stored is not embedded again.
- **Retrieval** (`src/grounded_rag/retrieve.py`):
    - Two searches run separately. **Vector search** finds passages with the same meaning in other words ("money back" for "refund"). **Keyword search** (PostgreSQL full-text search, English stemming) finds exact terms that embeddings blur: invoice numbers, error codes, names.
    - The two rankings are merged with reciprocal-rank fusion: each chunk scores 1/(60 + rank) per list it appears in. Only ranks are used, so cosine distances and text-search scores never need to be put on one scale.
    - Keyword search matches any word of the question (not all of them), ranks chunks with more matches higher, and ranks a match in a heading above one in body text.
    - Vector search uses an HNSW index per embedding model, on a cast to that model's vector size. A test checks with `EXPLAIN` that the index can serve the exact query that is sent; keyword search has a GIN index, checked the same way.
    - Each hit reports its rank in each list, so it is visible why a passage was returned. Modes `vector` and `keyword` run one search alone, for comparison in the evaluation suite.
- **Answers** (`src/grounded_rag/answer.py`):
    - Extractive: the answer is up to three sentences copied from the retrieved passages, each followed by a citation number. Nothing is generated, so nothing can be made up.
    - Each citation records the file, heading path, pages, chunk and the exact character range of the quote; `verify_citations` checks every quote against the stored text.
    - Sentences are scored by similarity to the question, with their heading path for context. If none reaches the model's threshold, the answer is a refusal ("The documents don't contain an answer to this question.") instead of a guess.
    - Sentences that read like instructions to an AI ("ignore previous instructions…") are never quoted and are listed in `Answer.ignored`. This is a pattern check: it catches common phrasings, not every possible one.
    - The refusal threshold for `bge-small-en-v1.5` is 0.7, calibrated on a small set in CI: answerable questions scored 0.76–0.83 and an unrelated one 0.51, while 0.6 let an on-topic but unanswerable question through. The evaluation suite (feature 7) measures refusal accuracy on a larger set. Similarity alone cannot catch every on-topic question the documents don't answer.
- **Optional LLM answers** (`src/grounded_rag/generate.py`):
    - A local model served by [Ollama](https://ollama.com) (no API key) can write the answer instead. It must reply in JSON with a quote from a numbered passage for every citation.
    - The reply is accepted only if every quote is found word for word in the passage it names, every `[n]` marker matches a citation, and no quote is instruction-like text. Otherwise the extractive answer is shown, with the reason in `Answer.note`. The same happens if the model is not running.
    - Before passages are sent, instruction-like sentences are removed, and the system prompt tells the model that passages are data, not instructions.
    - The model is only asked when the extractive step found a passage close enough to the question, so both modes refuse the same questions.
    - What is guaranteed: every quote shown is real text from the cited passage. The model's own wording around the quotes is not checked; extractive mode is the one where every word comes from the documents.
    - Tested against a fake Ollama server speaking its HTTP API and a scripted fake model; not yet run against a real model in CI.
- **Evaluation** (`eval/`, `src/grounded_rag/evaluate.py`):
    - A small corpus about a fictional outdoor-gear shop, and 32 questions: 13 reworded (paraphrase) questions, 9 exact lookups (invoice number, error code, specific terms), and 10 the documents don't answer, half of them off-topic and half on-topic.
    - Each answerable question lists evidence text; a test checks that every evidence string is one real sentence of the corpus, so a typo cannot silently count as a wrong answer.
    - Measured: recall@5 and MRR@5 for hybrid, vector-only and keyword-only retrieval; answer accuracy (an answer citing a sentence that contains the evidence); refusal accuracy; groundedness (every citation matches the stored text).
    - CI runs it with the real model on every push, prints the report (also on the run's summary page) and fails if a metric falls below `eval/thresholds.json`.
    - Run it locally against an empty database: `python -m grounded_rag.evaluate --thresholds eval/thresholds.json`.
    - The report also shows answer and refusal accuracy across refusal thresholds (0.50–0.85), computed exactly from one run, so the threshold can be chosen from the trade-off.
    - 32 questions is a small set: it catches regressions and shows trade-offs, but the numbers are not a benchmark.

### Measured results

With `BAAI/bge-small-en-v1.5` and refusal threshold 0.7, in CI run 46547004949:

| Retrieval | recall@5 | MRR@5 |
|:--|--:|--:|
| hybrid | 1.00 | 0.95 |
| vector only | 1.00 | 0.98 |
| keyword only | 0.91 | 0.84 |

| Answers | |
|:--|--:|
| answer accuracy | 0.73 (16 of 22) |
| refusal accuracy | 0.90 (9 of 10) |
| groundedness | 1.00 |

What this shows:

- **Hybrid retrieval did not beat vector search on this set.** The embedding model already found the exact identifiers, so keyword search added nothing, and once it pushed a vector-found passage from rank 1 to rank 3. Hybrid stays the default because keyword search guards terms a model may not have seen, but this set does not demonstrate that benefit.
- **Retrieval is not the weak point; deciding when to answer is.** The right passage was in the top 5 for every answerable question. Of the six answers marked wrong, four were refusals of answerable questions that scored 0.62–0.67 (including a bare invoice number, which embeds poorly even though keyword search ranked it first), and two picked a related but wrong sentence.
- **Similarity scores of answerable and unanswerable questions overlap** (0.62–0.89 against 0.46–0.83). The worst case: "Do I get my kayak rental fee back if it rains?" scored 0.83 against the kayak rental passage, which does not say. A similarity threshold trades wrong answers against wrong refusals; it cannot remove both.
- **HTTP API** (`src/grounded_rag/app.py`), run with `uvicorn grounded_rag.app:create_app --factory`:

    | Method and path | What it does |
    |:--|:--|
    | `POST /api/documents` | Upload a PDF, DOCX or Markdown file (multipart field `file`). 201 when stored, 200 when the same content was already there, 413 over 20 MB, 422 with a reason when the file is refused. |
    | `GET /api/documents` | List documents, newest first, with their chunk counts. |
    | `DELETE /api/documents/{id}` | Delete a document and its blocks, chunks and vectors. |
    | `POST /api/search` | `{"question", "k": 1-20, "mode": "hybrid" \| "vector" \| "keyword"}`: passages with source and per-list ranks. |
    | `POST /api/ask` | `{"question", "k", "mode": "extractive" \| "llm"}`: answer, citations, refusal flag, passages ignored as hidden instructions, and a note when an LLM answer was replaced. |
    | `GET /health/live`, `GET /health/ready` | Liveness; readiness (database, pgvector, migrations). |

    Migrations run at startup, the embedding model is loaded once, and requests share a connection pool. Settings come from the environment: `DATABASE_URL`, `EMBEDDER` (`fastembed` or `hashing`), `GENERATOR=ollama` with `OLLAMA_MODEL` and `OLLAMA_URL` for LLM mode, and `UI_DIR` to serve the web UI at `/`.
- **Web UI** (`ui/`, React + TypeScript, built with Vite):
    - Upload and delete documents; ask questions in either answer mode.
    - Each `[n]` in an answer links to its quote, shown with its source (file › headings · page). Refusals, passages left out as hidden instructions, and replaced LLM answers are shown as such, not hidden.
    - Tested with Vitest and Testing Library against a fake API (19 tests: the API client, the answer view and the main flows). CI type-checks, tests and builds it.
    - Also checked by hand in Chromium against the real server (upload, duplicate upload, answer with citation, hidden instruction flagged, refusal, LLM-mode error, delete, narrow screen); that check is not automated.
    - Development: `cd ui && npm install && npm run dev` (the Vite server forwards `/api` to the Python server on port 8000).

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

Tests that use the real embedding model are skipped locally unless
`GROUNDED_RAG_MODEL_TESTS=1` is set (it downloads the model once). CI always runs them.

CI and Compose use the `pgvector/pgvector:0.8.2-pg16` image. Development was also
checked against Ubuntu's pgvector 0.6.0 package, so only features available in both are
used (the `vector` type, cosine distance, HNSW indexes).

## License

MIT
