"""Composition root: the one place where concrete implementations are chosen and wired.

Each getter is cached, so every request shares one instance (one OpenAI client, one Pinecone
connection, one graph). To swap an implementation (e.g. Neo4j instead of NetworkX), change it here.
"""

from functools import lru_cache

from app.core.config import get_settings
from app.rag.graph_rag import GraphRAG
from app.rag.traditional import TraditionalRAG
from app.services.document_registry import DocumentRegistry
from app.services.extraction import EntityExtractor
from app.services.graph_store import GraphStore, NetworkXGraphStore
from app.services.ingestion import IngestionService
from app.services.llm import LLMClient
from app.services.vector_store import PineconeVectorStore


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient(get_settings())


@lru_cache
def get_vector_store() -> PineconeVectorStore:
    return PineconeVectorStore(get_settings())


@lru_cache
def get_graph_store() -> GraphStore:
    return NetworkXGraphStore(get_settings().graph_path)


@lru_cache
def get_document_registry() -> DocumentRegistry:
    return DocumentRegistry(get_settings().documents_path)


@lru_cache
def get_ingestion_service() -> IngestionService:
    return IngestionService(
        settings=get_settings(),
        llm=get_llm(),
        vector_store=get_vector_store(),
        graph_store=get_graph_store(),
        extractor=EntityExtractor(get_llm()),
        registry=get_document_registry(),
    )


@lru_cache
def get_traditional_rag() -> TraditionalRAG:
    return TraditionalRAG(get_llm(), get_vector_store(), get_settings().top_k)


@lru_cache
def get_graph_rag() -> GraphRAG:
    settings = get_settings()
    return GraphRAG(
        llm=get_llm(),
        vector_store=get_vector_store(),
        graph_store=get_graph_store(),
        default_top_k=settings.top_k,
        hops=settings.graph_hops,
        max_relationships=settings.graph_max_relationships,
    )
