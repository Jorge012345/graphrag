"""Document ingestion: one pipeline feeds both RAG and GraphRAG.

    text -> chunks -> embeddings -> Pinecone ("chunks" namespace)         <- used by RAG and GraphRAG
                   -> LLM extraction -> knowledge graph                     <- used by GraphRAG
                                     -> entity embeddings -> Pinecone ("entities" namespace)

Deleting a document runs the same pipeline backwards.
"""

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from time import perf_counter

from app.core.config import Settings
from app.core.exceptions import DocumentNotFoundError, EmptyDocumentError
from app.schemas.documents import DeleteDocumentResponse, DocumentInfo, IngestResponse
from app.services.chunking import split_text
from app.services.document_registry import DocumentRegistry
from app.services.extraction import EntityExtractor, ExtractionResult
from app.services.graph_store import GraphStore
from app.services.llm import LLMClient
from app.services.vector_store import (
    CHUNK_NAMESPACE,
    ENTITY_NAMESPACE,
    PineconeVectorStore,
    VectorRecord,
)

logger = logging.getLogger(__name__)


def entity_vector_id(key: str) -> str:
    return "entity-" + hashlib.sha1(key.encode()).hexdigest()[:24]


def chunk_ids_for(document_id: str, chunk_count: int) -> list[str]:
    return [f"{document_id}-{i}" for i in range(chunk_count)]


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        vector_store: PineconeVectorStore,
        graph_store: GraphStore,
        extractor: EntityExtractor,
        registry: DocumentRegistry,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._vectors = vector_store
        self._graph = graph_store
        self._extractor = extractor
        self._registry = registry

    def ingest(self, source: str, text: str) -> IngestResponse:
        started = perf_counter()
        chunks = split_text(text, self._settings.chunk_size, self._settings.chunk_overlap)
        if not chunks:
            raise EmptyDocumentError(f"'{source}' contains no text")

        # Same content -> same ids, so uploading a document twice overwrites instead of duplicating.
        document_id = hashlib.sha256(text.encode()).hexdigest()[:12]
        chunk_ids = chunk_ids_for(document_id, len(chunks))

        self._index_chunks(document_id, source, chunk_ids, chunks)
        extractions = self._extract_all(chunks)
        entity_keys, relationship_count = self._update_graph(chunk_ids, extractions)
        self._index_entities(entity_keys)
        self._graph.save()
        self._registry.upsert(
            DocumentInfo(
                document_id=document_id,
                source=source,
                chunks=len(chunks),
                entities=len(entity_keys),
                relationships=relationship_count,
                ingested_at=datetime.now(UTC),
            )
        )

        logger.info("Ingested '%s': %d chunks, %d entities", source, len(chunks), len(entity_keys))
        return IngestResponse(
            document_id=document_id,
            source=source,
            chunks=len(chunks),
            entities=len(entity_keys),
            relationships=relationship_count,
            elapsed_ms=int((perf_counter() - started) * 1000),
        )

    def list_documents(self) -> list[DocumentInfo]:
        return self._registry.list()

    def delete_document(self, document_id: str) -> DeleteDocumentResponse:
        document = self._registry.get(document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document '{document_id}' not found")

        chunk_ids = chunk_ids_for(document_id, document.chunks)
        self._vectors.delete(chunk_ids, CHUNK_NAMESPACE)

        removal = self._graph.remove_chunks(set(chunk_ids))
        self._vectors.delete([entity_vector_id(k) for k in removal.removed], ENTITY_NAMESPACE)
        self._index_entities(set(removal.updated))  # their descriptions changed: re-embed
        self._graph.save()
        self._registry.remove(document_id)

        logger.info("Deleted '%s': %d entities removed", document.source, len(removal.removed))
        return DeleteDocumentResponse(
            document_id=document_id,
            source=document.source,
            chunks_deleted=len(chunk_ids),
            entities_removed=len(removal.removed),
            entities_updated=len(removal.updated),
        )

    def reset(self) -> None:
        self._vectors.clear_namespace(CHUNK_NAMESPACE)
        self._vectors.clear_namespace(ENTITY_NAMESPACE)
        self._graph.clear()
        self._registry.clear()

    # ---- steps --------------------------------------------------------------------------

    def _index_chunks(
        self, document_id: str, source: str, chunk_ids: list[str], chunks: list[str]
    ) -> None:
        embeddings = self._llm.embed(chunks)
        records = [
            VectorRecord(
                id=chunk_id,
                values=vector,
                metadata={"document_id": document_id, "source": source, "chunk_index": i, "text": chunk},
            )
            for i, (chunk_id, chunk, vector) in enumerate(zip(chunk_ids, chunks, embeddings))
        ]
        self._vectors.upsert(records, CHUNK_NAMESPACE)

    def _extract_all(self, chunks: list[str]) -> list[ExtractionResult]:
        # Extraction is one LLM call per chunk: run them in parallel.
        with ThreadPoolExecutor(max_workers=self._settings.extraction_concurrency) as pool:
            return list(pool.map(self._extractor.extract, chunks))

    def _update_graph(
        self, chunk_ids: list[str], extractions: list[ExtractionResult]
    ) -> tuple[set[str], int]:
        entity_keys: set[str] = set()
        relationship_count = 0
        for chunk_id, extraction in zip(chunk_ids, extractions):
            for entity in extraction.entities:
                key = self._graph.add_entity(entity.name, entity.type, entity.description, chunk_id)
                if key:
                    entity_keys.add(key)
            for rel in extraction.relationships:
                if self._graph.add_relationship(rel.source, rel.target, rel.description, chunk_id):
                    relationship_count += 1
        return entity_keys, relationship_count

    def _index_entities(self, entity_keys: set[str]) -> None:
        """Embed each entity so a question can be matched to the graph's entry points."""
        entities = {key: self._graph.get_entity(key) for key in entity_keys}
        entities = {key: e for key, e in entities.items() if e is not None}
        if not entities:
            return

        texts = [f"{e.name} ({e.type}): {e.description}" for e in entities.values()]
        embeddings = self._llm.embed(texts)
        records = [
            VectorRecord(
                id=entity_vector_id(key),
                values=vector,
                metadata={"key": key, "name": entity.name, "type": entity.type},
            )
            for (key, entity), vector in zip(entities.items(), embeddings)
        ]
        self._vectors.upsert(records, ENTITY_NAMESPACE)
