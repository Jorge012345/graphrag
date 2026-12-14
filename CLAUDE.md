# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A FastAPI demo that compares traditional vector RAG with GraphRAG (local search) over the same uploaded documents. Stack: OpenAI (embeddings, chat, entity extraction), Pinecone serverless (one index, two namespaces), and a NetworkX knowledge graph saved to a JSON file. The README has the demo script, the API table and the tuning knobs.

## Commands

The local virtualenv is `venv/`. The README says `.venv`; both are git-ignored.

```bash
source venv/bin/activate
pip install -r requirements-dev.txt        # runtime deps + pytest
uvicorn app.main:app --reload              # Swagger at :8000/docs, graph viewer at :8000/graph
pytest -q                                  # unit tests, no network or API keys needed
pytest tests/test_graph_store.py::test_name -q   # single test
```

No linter or formatter is configured.

The app needs `OPENAI_API_KEY` and `PINECONE_API_KEY` in `.env` (template: `.env.example`). Startup connects to Pinecone in `lifespan` (`app/main.py`) and creates the index if it is missing, so bad keys fail at boot.

## Architecture

**Composition root.** `app/api/dependencies.py` is the only place concrete classes are built and wired. Every getter is `@lru_cache`d, so the whole process shares one LLM client, one Pinecone connection, one graph and one registry. To swap an implementation (for example a Neo4j `GraphStore`), change it there. Routes in `app/api/routes/` are thin HTTP adapters: blocking service calls go through `run_in_threadpool`, and `/query/compare` runs both strategies in parallel with `asyncio.gather`.

**Errors.** Services raise subclasses of `AppError` (`app/core/exceptions.py`). Each subclass carries its own `status_code`, and one handler in `main.py` turns them into JSON responses. Add new error cases as new subclasses; don't raise `HTTPException` from services.

**Ingestion** (`app/services/ingestion.py`) is one pipeline that feeds both strategies:
- `document_id` is a sha256 of the content, and chunk ids are `{document_id}-{i}`. Re-uploading the same text overwrites rather than duplicates.
- Chunks are embedded into the Pinecone `chunks` namespace, with the chunk text stored in metadata. Nothing else stores the text.
- One LLM extraction call per chunk (run in a thread pool sized by `EXTRACTION_CONCURRENCY`) produces entities and relationships. These go into the graph, and each entity is then embedded into the `entities` namespace under the id `entity_vector_id(key)`.
- `DocumentRegistry` (`data/documents.json`) records each document's chunk count, which is how deletion rebuilds its chunk ids.

**Graph provenance** (`app/services/graph_store.py`). Every node and edge has `mentions: {chunk_id: description}`. This is what makes per-document deletion exact: `remove_chunks` drops those mentions, deletes nodes and edges left with no mentions, and reports which entities were `updated` so their embeddings get recomputed. Entities are keyed by `entity_key(name)`, which lowercases and collapses whitespace. A relationship is dropped if either endpoint wasn't extracted as an entity. `GraphStore` is a `Protocol`; `NetworkXGraphStore` locks with an RLock and saves atomically (tmp file + replace). `_upgrade_legacy` migrates graph files saved in the older format.

**Retrieval** (`app/rag/`). Both strategies give the LLM the same number of chunks (`TOP_K`) so the comparison is fair, and they share prompts in `prompts.py`.
- `traditional.py`: top-k nearest neighbours in `chunks`.
- `graph_rag.py`: top-k nearest neighbours in `entities` (the seeds), then `neighborhood()` walks `GRAPH_HOPS` hops over an undirected view. It keeps the `GRAPH_MAX_RELATIONSHIPS` strongest edges, preferring edges touching a seed and then edges with the most mentions. Chunks are ranked by how many of the collected facts they back (seed mentions count double), and the top chunks are fetched by id from Pinecone. The response includes the entities and relationships used.

**State and scaling limits.** The graph and registry are local JSON files under `data/`, which is git-ignored except `data/samples/`. This only works with a single API process. Pinecone serverless is eventually consistent, so querying right after an upload can miss new vectors.

## Tests

The tests use in-memory fakes, not mocks of the SDKs. `tests/test_document_deletion.py` defines `FakeLLM`, `FakeVectors` and `FakeExtractor` and builds an `IngestionService` directly. Follow that pattern so tests never touch OpenAI or Pinecone.

## Other files

- `data/samples/*.md`: three demo documents whose facts are deliberately spread across files, so multi-hop questions need the graph.
- `app/static/graph.html`: the browser graph viewer, served at `/graph` and fed by the `graph` routes.
- `docs/*.html`: standalone explainer pages, not used by the app.
