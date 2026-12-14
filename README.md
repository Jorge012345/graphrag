# GraphRAG vs. traditional RAG: a FastAPI demo

Upload documents, then ask the same question two ways and compare the answers:

| | Traditional RAG | GraphRAG |
|---|---|---|
| **Retrieves** | The k chunks whose embeddings are closest to the question | The entities closest to the question, then everything **connected** to them in a knowledge graph |
| **Good at** | Questions whose answer sits in one passage ("What is Project Atlas?") | Multi-hop questions where the facts are spread over several documents ("Who leads the team that built the database Atlas depends on?") and relationship questions ("How is X connected to Y?") |
| **Weak at** | Facts that don't share words with the question are never retrieved | Costs more to ingest (one LLM call per chunk); results depend on extraction quality |
| **Explainability** | "These chunks looked similar" | "These entities and relationships led to the answer" (returned in the response) |

Stack: **Python, FastAPI, OpenAI** (embeddings + chat + entity extraction), **Pinecone** serverless (free plan), **NetworkX** knowledge graph.

## How it works

```
                          ┌──────────── INGESTION (POST /documents) ────────────┐
 document ─► chunks ─┬─► embed ─► Pinecone ns "chunks"     (text in metadata)
                     └─► LLM extracts entities + relationships ─► knowledge graph (data/graph.json)
                                                             └─► embed entities ─► Pinecone ns "entities"

 RAG       question ─► embed ─► top-k "chunks" ───────────────────────────────► LLM ─► answer
 GraphRAG  question ─► embed ─► top-k "entities" ─► walk graph N hops ─► related
                                entities + relationships + their source chunks ─► LLM ─► answer
```

Both strategies send the LLM the same number of chunks (`TOP_K`). The difference is **which** chunks, plus GraphRAG also sends the entity and relationship facts it found along the way.

## Project layout

```
app/
├── main.py                  FastAPI app, startup checks, error handling
├── core/                    settings (.env) and domain exceptions
├── api/
│   ├── dependencies.py      composition root: the one place implementations are wired
│   └── routes/              documents · query · graph  (HTTP layer only, no logic)
├── schemas/                 Pydantic request/response models (the API contract)
├── services/
│   ├── llm.py               OpenAI wrapper (embed / chat)
│   ├── vector_store.py      Pinecone wrapper (upsert / query / fetch)
│   ├── graph_store.py       GraphStore interface + NetworkX implementation
│   ├── extraction.py        LLM → entities & relationships
│   ├── chunking.py          word-window chunking
│   └── ingestion.py         the ingestion pipeline
└── rag/
    ├── traditional.py       vector-only RAG
    ├── graph_rag.py         GraphRAG (local search)
    └── prompts.py           shared prompts
data/samples/                3 demo documents (facts deliberately spread across files)
tests/                       unit tests (no network needed)
```

## Setup

1. **Keys**
   - OpenAI: https://platform.openai.com/api-keys
   - Pinecone: create a free account at https://app.pinecone.io and copy the API key. You don't need to create an index: the app creates `graphrag-demo` (1536 dims, cosine, aws/us-east-1) on first start.
2. **Fill in `.env`**: it was copied from `.env.example`. Set `OPENAI_API_KEY` and `PINECONE_API_KEY`. `.env` is git-ignored.
3. **Install and run**
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-dev.txt
   uvicorn app.main:app --reload
   ```
4. Open **http://localhost:8000/docs**: interactive Swagger UI where you can try every endpoint.

## Demo script

```bash
# 1. Upload the three sample docs (each takes a few seconds: one LLM extraction per chunk)
for f in data/samples/*.md; do curl -s -F "file=@$f" localhost:8000/api/v1/documents; echo; done

# 2. Look at the graph that was built
curl -s localhost:8000/api/v1/graph/stats | python3 -m json.tool
curl -s "localhost:8000/api/v1/graph/entities/Kestrel" | python3 -m json.tool

# 3. A multi-hop question: Atlas → Kestrel → Helix Team → Priya Nair → Tidewater Analytics (3 files)
curl -s localhost:8000/api/v1/query/compare -H 'Content-Type: application/json' \
  -d '{"question": "Who leads the team that built the database Project Atlas depends on, and where did that person work before?"}' \
  | python3 -m json.tool
```

More questions to try with `/compare`:
- *"How is Elena Vargas connected to the company that funded Nimbus Labs?"* (founder → board seat → Green Horizon Fund → Series A)
- *"Which engineer is mentored by the leader of the team that built Project Atlas, and what does she work on?"* (Atlas → Orion → Marcus Chen → Sofia Reyes → Kestrel)
- *"What is Project Beacon?"* (single-hop: both should do well, which is also a useful result)

In each response, compare `rag.sources` with `graphrag.sources`, and read `graphrag.relationships` to see the path the graph followed.

> **Note**: Pinecone serverless is eventually consistent. If you query immediately after uploading, wait a few seconds and retry.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/documents` | Upload a `.txt`/`.md` file (multipart `file`) |
| `POST` | `/api/v1/documents/text` | Ingest raw text: `{"title", "text"}` |
| `GET` | `/api/v1/documents` | List uploaded documents (with their `document_id`) |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete one document: its chunks, and the graph facts only it contributed |
| `DELETE` | `/api/v1/documents` | Wipe vectors and graph (start the demo over) |
| `POST` | `/api/v1/query/rag` | `{"question", "top_k"?}` → traditional RAG |
| `POST` | `/api/v1/query/graphrag` | Same body → GraphRAG |
| `POST` | `/api/v1/query/compare` | Same body → both, run in parallel |
| `GET` | `/api/v1/graph/stats` | Entity/relationship counts, most connected entities |
| `GET` | `/api/v1/graph/entities/{name}` | One entity and its relationships |

## Tuning knobs (`.env`)

- `TOP_K=3`: kept small on purpose so differences show up on a small corpus. With a large `TOP_K` and only 3 documents, plain RAG gets everything anyway.
- `GRAPH_HOPS=2`: how far to walk from matched entities. 1 is precise; 2–3 finds longer chains but brings in more noise.
- `CHUNK_SIZE` / `CHUNK_OVERLAP`: measured in words.
- `OPENAI_CHAT_MODEL`: `gpt-4o-mini` is cheap and good enough for extraction. If your model rejects `temperature`, remove the `OPENAI_TEMPERATURE` line.

## Tests

```bash
pytest -q
```

## Scaling it beyond a demo

The code is layered so each of these is a local change:

- **Shared graph** → implement `GraphStore` with Neo4j or Amazon Neptune and swap it in `api/dependencies.py`. The JSON-file graph only works with a single API process.
- **Long ingestion** → move `IngestionService.ingest` to a background worker (Celery/RQ/arq) and return a job id. Today the upload request waits for extraction to finish.
- **Better entity merging** → add an entity-resolution step ("Atlas" vs. "Project Atlas") with embedding similarity or an LLM pass.
- **Global questions** ("What are the main themes across all documents?") → add Microsoft-GraphRAG-style *community summaries*: cluster the graph (e.g. Leiden), summarise each community with the LLM, and answer from the summaries.
- **More file types** → add PDF/DOCX parsing before `split_text`.
- **Hybrid retrieval** → merge the vector top-k with the graph's chunks for the best of both.
