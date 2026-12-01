# grounded-rag

[![CI](https://github.com/nexusknox/grounded-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nexusknox/grounded-rag/actions/workflows/ci.yml)

Document Q&A that answers only from your documents, cites the exact sentence behind
every answer, refuses when the documents don't contain the answer, and measures its
own accuracy on every change.

![The web UI answering a question with a cited quote, and flagging a passage that tried to give instructions](docs/screenshot.png)

- **No API key, no GPU.** Embeddings come from a small open model run locally on CPU. An optional local LLM (through Ollama) can write answers, but nothing requires it.
- **Every answer is checkable.** By default, answers are sentences copied from your documents, each with its file, heading path, page and character range. A test can check every citation against the stored text, and the evaluation suite does, for every answer.
- **It says when it doesn't know.** If no passage is close enough to the question, the answer is a refusal, not a guess.
- **Measured, not assumed.** A question set with known answers runs against the real model in CI, and the results, including the weak spots, are below.

## Quick start

Needs Docker.

```bash
docker compose up --build
```

Open http://localhost:8000, add a PDF, Word or Markdown file, and ask a question. The
first build downloads the embedding model (about 70 MB) into the image; after that, the
app needs no internet access.

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        F[PDF / DOCX / Markdown] --> P[Parse into blocks:<br/>headings, paragraphs,<br/>lists, tables]
        P --> C[Chunk at headings,<br/>sized in model tokens]
        C --> E[Embed locally<br/>bge-small-en-v1.5]
    end
    E --> DB[(PostgreSQL<br/>pgvector HNSW +<br/>full-text GIN)]
    subgraph Ask
        Q[Question] --> V[Vector search]
        Q --> K[Keyword search]
        V --> R[Reciprocal-rank fusion]
        K --> R
        R --> A{Best sentence<br/>close enough?}
        A -- no --> X[Refuse]
        A -- yes --> S[Quote sentences<br/>with citations]
        A -- yes, LLM mode --> L[Local LLM answers;<br/>every quote checked<br/>against its passage]
        L -- check fails --> S
    end
    DB --> V
    DB --> K
```

1. **Parse.** PDF, DOCX and Markdown become one structure: headings with levels, paragraphs, list items with depth, and tables, with page numbers for PDFs. The file type comes from the file's content, not its name.
2. **Chunk.** A chunk never crosses a heading and records its heading path (`Returns > Refunds`), the blocks it came from and its pages. Sizes are counted with the embedding model's own tokenizer, so every chunk fits the model.
3. **Embed and store.** Vectors, chunks and the document are saved in one transaction. Re-uploading the same content, under any name, finds the stored copy instead of embedding it again.
4. **Retrieve.** Vector search finds passages that mean the same thing in other words; PostgreSQL full-text search finds exact terms such as invoice numbers and error codes. The two rankings are merged by reciprocal-rank fusion, which uses only ranks, so the two kinds of score never need a common scale.
5. **Answer.** Sentences from the retrieved passages are scored against the question. The best ones (up to three) are quoted with citations, or, if none reaches the model's threshold, the answer is a refusal.

## Measured results

The evaluation set (`eval/`) is a fictional shop's policy documents and 32 questions:
13 reworded questions, 9 exact lookups (an invoice number, an error code, specific
terms), and 10 questions the documents don't answer, half off-topic and half on-topic.
CI runs it with the real model on every push. Results with `BAAI/bge-small-en-v1.5` and
refusal threshold 0.7 (CI run 46547004949):

| Retrieval | recall@5 | MRR@5 |
|:--|--:|--:|
| hybrid (default) | 1.00 | 0.95 |
| vector only | 1.00 | 0.98 |
| keyword only | 0.91 | 0.84 |

| Answers | |
|:--|--:|
| answer accuracy | 0.73 (16 of 22) |
| refusal accuracy | 0.90 (9 of 10) |
| groundedness (citations match the stored text) | 1.00 |

How the refusal threshold trades the two kinds of error (same run):

| Threshold | 0.60 | 0.65 | **0.70** | 0.75 | 0.80 |
|:--|--:|--:|--:|--:|--:|
| answer accuracy | 0.95 | 0.86 | **0.73** | 0.68 | 0.27 |
| refusal accuracy | 0.60 | 0.80 | **0.90** | 0.90 | 0.90 |

What the numbers show:

- **Retrieval is not the weak point; deciding when to answer is.** The right passage was in the top 5 for every answerable question. Most wrong answers at 0.7 are refusals of answerable questions that scored 0.62–0.67, including a bare invoice number, which embeds poorly even though keyword search ranked it first.
- **No threshold separates the two groups.** Answerable questions scored 0.62–0.89 and unanswerable ones 0.46–0.83. The hardest case: "Do I get my kayak rental fee back if it rains?" scores 0.83 against the kayak rental passage, which doesn't say. 0.7 favours refusing: a wrong refusal costs a rephrased question; a confident wrong answer costs trust.
- **Hybrid retrieval did not beat vector search on this set.** The model already found the exact identifiers, so keyword search added nothing, and in one case pushed a vector-found passage from rank 1 to 3. Hybrid stays the default as a guard for terms a model has not seen, but this set doesn't show that benefit.
- **32 questions is a small set.** It catches regressions and shows trade-offs; it is not a benchmark. CI fails if a metric drops below the floors in `eval/thresholds.json`, set just under these values.

## Design decisions

| Decision | Why | Trade-off |
|:--|:--|:--|
| Extractive answers by default | Nothing is generated, so nothing can be made up, and every word links to its source. | Answers read as quotes, not prose. |
| Optional LLM answers must quote their passages, and every quote is checked word for word | An LLM's answer is only shown if its evidence is real; otherwise the extractive answer is shown with the reason. | The model's own wording around the quotes is not verified. |
| Chunks sized in model tokens, heading path included | IDs, URLs and non-English text take several tokens per word; a word-based limit silently overflows the model's input (a test shows it). | Chunking depends on the model's tokenizer. |
| One PostgreSQL for documents, vectors and full-text search | One system to run and back up; transactions cover a document and all its derived data. | Very large collections may need a dedicated vector store. |
| Vector column without a fixed size, indexed per model on a cast | Switching models needs no migration; a foreign key and a `vector_dims` check keep each model's vectors one size. | Queries must repeat the cast to use the index (tests check with `EXPLAIN` that they do). |
| Rank fusion instead of score blending | Cosine distances and text-search scores are not comparable; ranks are. | Ignores how much better the top result is. |

## Security

Uploads and document text are treated as untrusted:

- **File types** are detected from the file's content, so renaming a file cannot choose its parser.
- **Size limits:** uploads are limited to 20 MB, PDFs to 500 pages, and DOCX archives to 100 MB uncompressed, which guards against zip bombs.
- **XML DTDs:** a DOCX whose XML declares a DTD is refused. Word never writes one, and testing showed that python-docx silently drops the text around entity references.
- **Hidden instructions:** sentences that read like instructions to an AI ("ignore previous instructions…") are never quoted, are removed before passages reach an LLM, and are reported in the answer. This is a pattern check: it catches common phrasings, not every possible one.
- **Error messages:** health checks report a reason, never connection details.

## API

| Method and path | What it does |
|:--|:--|
| `POST /api/documents` | Upload a file (multipart field `file`). 201 when stored, 200 when the same content was already there, 413 over 20 MB, 422 with the reason when a file is refused. |
| `GET /api/documents` | List documents, newest first, with their chunk counts. |
| `DELETE /api/documents/{id}` | Delete a document with its blocks, chunks and vectors. |
| `POST /api/search` | `{"question", "k": 1-20, "mode": "hybrid" \| "vector" \| "keyword"}`: passages with source and their rank in each search. |
| `POST /api/ask` | `{"question", "k", "mode": "extractive" \| "llm"}`: answer, citations, refusal flag, passages left out as hidden instructions, and a note when an LLM answer was replaced. |
| `GET /health/live`, `GET /health/ready` | Liveness; readiness (database reachable, pgvector installed, migrations applied). |

Interactive documentation is at `/docs` when the server is running.

```bash
curl -F "file=@handbook.pdf" http://localhost:8000/api/documents
curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" \
     -d '{"question": "How long do refunds take?"}'
```

## Configuration

| Variable | Default | Meaning |
|:--|:--|:--|
| `DATABASE_URL` | (required) | PostgreSQL with pgvector, e.g. `postgresql://rag:rag@localhost:5432/rag`. |
| `EMBEDDER` | `fastembed` | `fastembed` runs `BAAI/bge-small-en-v1.5` locally. `hashing` is a word-hashing stand-in for offline development and tests; it is **not semantic**. |
| `GENERATOR` | (empty) | `ollama` enables LLM answers (`"mode": "llm"`). |
| `OLLAMA_MODEL`, `OLLAMA_URL` | `llama3.2`, `http://localhost:11434` | The Ollama model and server. |
| `UI_DIR` | (empty) | A built web UI to serve at `/` (the Docker image sets it). |

To use LLM answers with Docker, run Ollama on the host (`ollama pull llama3.2`) and
uncomment the `GENERATOR` lines in `docker-compose.yml`.

## Development

Needs Python 3.11+, Node 22 for the UI, and Docker for the database.

```bash
docker compose up -d db
export DATABASE_URL=postgresql://rag:rag@localhost:5432/rag
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
uvicorn grounded_rag.app:create_app --factory --reload   # API on port 8000

cd ui && npm install
npm test && npm run dev                                   # UI on port 5173
```

- Each test creates its own empty database and drops it afterwards.
- Tests that need the real embedding model run only when `GROUNDED_RAG_MODEL_TESTS=1` is set (the model is downloaded once). CI always sets it.
- The evaluation runs against an empty database: `python -m grounded_rag.evaluate --thresholds eval/thresholds.json`.

What CI checks on every push:

- **Python 3.11, 3.12 and 3.13:** lint, strict type checks, and the test suite against PostgreSQL with pgvector. That includes the real-model tests and the evaluation with its floors.
- **The web UI:** type checks, tests and a production build.
- **The Docker stack:**
  - built from scratch;
  - a document uploaded and a question answered with the right citation;
  - the UI served;
  - the model loaded in a container with no network.

Testing practices used throughout:

- **Property-based tests** check, over random documents, that chunking never loses, duplicates or reorders text.
- **Concurrency tests** check that simultaneous uploads of one document store it once, and that migrations and index creation are safe to run at the same time.
- **Deliberate breakage:** each safeguard was broken on purpose to confirm a test fails.

## Limitations

- **Refusal comes from a similarity threshold.** On-topic questions that the documents don't answer can still get an answer (see Measured results).
- **No OCR.** Scanned PDFs without a text layer are refused with a message.
- **English only.** Full-text search uses English stemming and the default model is English.
- **Hidden-instruction detection is pattern-based.** It catches common phrasings, not all.
- **The LLM mode is untested with a real model.** It has been tested against a fake Ollama server and scripted replies.
- **No authentication.** Run it on a trusted network or behind a proxy that adds it.

## License

MIT
