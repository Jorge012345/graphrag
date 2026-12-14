"""Traditional RAG: embed the question, take the top-k most similar chunks, answer from them."""

from time import perf_counter

from app.rag.prompts import (
    ANSWER_SYSTEM_PROMPT,
    NO_CONTEXT_ANSWER,
    build_user_prompt,
    format_sources,
)
from app.schemas.query import QueryResponse, SourceChunk
from app.services.llm import LLMClient
from app.services.vector_store import CHUNK_NAMESPACE, PineconeVectorStore


class TraditionalRAG:
    def __init__(self, llm: LLMClient, vector_store: PineconeVectorStore, default_top_k: int) -> None:
        self._llm = llm
        self._vectors = vector_store
        self._default_top_k = default_top_k

    def answer(self, question: str, top_k: int | None = None) -> QueryResponse:
        started = perf_counter()

        matches = self._vectors.query(
            self._llm.embed_one(question), top_k or self._default_top_k, CHUNK_NAMESPACE
        )
        sources = [
            SourceChunk(
                id=m.id,
                source=m.metadata.get("source", ""),
                text=m.metadata.get("text", ""),
                score=round(m.score, 4),
            )
            for m in matches
        ]

        answer = (
            self._llm.chat(ANSWER_SYSTEM_PROMPT, build_user_prompt(question, format_sources(sources)))
            if sources
            else NO_CONTEXT_ANSWER
        )
        return QueryResponse(
            strategy="rag",
            question=question,
            answer=answer,
            sources=sources,
            elapsed_ms=int((perf_counter() - started) * 1000),
        )
