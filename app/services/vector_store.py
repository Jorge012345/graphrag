"""Pinecone access. Chunks and entities live in the same index, in separate namespaces."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import NotFoundException

from app.core.config import Settings
from app.core.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

CHUNK_NAMESPACE = "chunks"
ENTITY_NAMESPACE = "entities"


@dataclass(frozen=True)
class VectorRecord:
    id: str
    values: list[float]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class VectorMatch:
    id: str
    score: float
    metadata: dict[str, Any]


class PineconeVectorStore:
    _UPSERT_BATCH_SIZE = 100
    _DELETE_BATCH_SIZE = 1000  # Pinecone's limit per delete request

    def __init__(self, settings: Settings) -> None:
        self._client = Pinecone(api_key=settings.pinecone_api_key)
        self._ensure_index(settings)
        self._index = self._client.Index(settings.pinecone_index_name)

    def _ensure_index(self, settings: Settings) -> None:
        name = settings.pinecone_index_name
        if not self._client.has_index(name):
            logger.info("Creating Pinecone index '%s'", name)
            self._client.create_index(
                name=name,
                dimension=settings.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
            )
            return

        dimension = self._client.describe_index(name).dimension
        if dimension != settings.embedding_dimension:
            raise ConfigurationError(
                f"Pinecone index '{name}' has dimension {dimension}, "
                f"but EMBEDDING_DIMENSION is {settings.embedding_dimension}"
            )

    def upsert(self, records: Sequence[VectorRecord], namespace: str) -> None:
        for start in range(0, len(records), self._UPSERT_BATCH_SIZE):
            batch = records[start : start + self._UPSERT_BATCH_SIZE]
            self._index.upsert(
                vectors=[{"id": r.id, "values": r.values, "metadata": r.metadata} for r in batch],
                namespace=namespace,
            )

    def query(self, vector: list[float], top_k: int, namespace: str) -> list[VectorMatch]:
        response = self._index.query(
            vector=vector, top_k=top_k, namespace=namespace, include_metadata=True
        )
        return [
            VectorMatch(id=m.id, score=m.score, metadata=dict(m.metadata or {}))
            for m in response.matches
        ]

    def fetch(self, ids: Sequence[str], namespace: str) -> dict[str, dict[str, Any]]:
        if not ids:
            return {}
        response = self._index.fetch(ids=list(ids), namespace=namespace)
        return {vid: dict(vector.metadata or {}) for vid, vector in response.vectors.items()}

    def delete(self, ids: Sequence[str], namespace: str) -> None:
        for start in range(0, len(ids), self._DELETE_BATCH_SIZE):
            self._index.delete(ids=list(ids[start : start + self._DELETE_BATCH_SIZE]), namespace=namespace)

    def clear_namespace(self, namespace: str) -> None:
        try:
            self._index.delete(delete_all=True, namespace=namespace)
        except NotFoundException:
            pass  # namespace never existed
