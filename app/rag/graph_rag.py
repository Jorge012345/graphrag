"""GraphRAG (local search):

1. Embed the question and find the most similar ENTITIES (not chunks) in Pinecone.
2. Walk the knowledge graph `hops` steps out from those entities.
3. Collect the related entities, their relationships, and the chunks those facts came from.
4. Answer from that structured context plus the supporting passages.

Step 2 is the difference: facts spread across documents that never mention the question's
words still get pulled in, because they are *connected* to what the question is about.
"""

from time import perf_counter

from app.rag.prompts import (
    ANSWER_SYSTEM_PROMPT,
    NO_CONTEXT_ANSWER,
    build_user_prompt,
    format_graph,
    format_sources,
)
from app.schemas.query import QueryResponse, SourceChunk
from app.services.graph_store import GraphStore
from app.services.llm import LLMClient
from app.services.vector_store import CHUNK_NAMESPACE, ENTITY_NAMESPACE, PineconeVectorStore


class GraphRAG:
    def __init__(
        self,
        llm: LLMClient,
        vector_store: PineconeVectorStore,
        graph_store: GraphStore,
        default_top_k: int,
        hops: int,
        max_relationships: int,
    ) -> None:
        self._llm = llm
        self._vectors = vector_store
        self._graph = graph_store
        self._default_top_k = default_top_k
        self._hops = hops
        self._max_relationships = max_relationships

    def answer(self, question: str, top_k: int | None = None) -> QueryResponse:
        started = perf_counter()
        top_k = top_k or self._default_top_k

        # 1. Entry points into the graph
        entity_matches = self._vectors.query(self._llm.embed_one(question), top_k, ENTITY_NAMESPACE)
        seed_keys = [m.metadata["key"] for m in entity_matches if "key" in m.metadata]

        # 2-3. Expand through the graph
        context = self._graph.neighborhood(seed_keys, self._hops, self._max_relationships)
        sources = self._load_chunks(context.chunk_ids[:top_k])

        # 4. Answer
        if context.entities:
            prompt_context = f"{format_graph(context.entities, context.relationships)}\n\n{format_sources(sources)}"
            answer = self._llm.chat(ANSWER_SYSTEM_PROMPT, build_user_prompt(question, prompt_context))
        else:
            answer = NO_CONTEXT_ANSWER

        return QueryResponse(
            strategy="graphrag",
            question=question,
            answer=answer,
            sources=sources,
            entities=context.entities,
            relationships=context.relationships,
            elapsed_ms=int((perf_counter() - started) * 1000),
        )

    def _load_chunks(self, chunk_ids: list[str]) -> list[SourceChunk]:
        fetched = self._vectors.fetch(chunk_ids, CHUNK_NAMESPACE)
        return [
            SourceChunk(id=cid, source=fetched[cid].get("source", ""), text=fetched[cid].get("text", ""))
            for cid in chunk_ids
            if cid in fetched
        ]
