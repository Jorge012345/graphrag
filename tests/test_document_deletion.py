"""Delete flow end to end, with OpenAI and Pinecone replaced by in-memory fakes."""

import pytest

from app.core.config import Settings
from app.core.exceptions import DocumentNotFoundError
from app.services.document_registry import DocumentRegistry
from app.services.extraction import ExtractedEntity, ExtractedRelationship, ExtractionResult
from app.services.graph_store import NetworkXGraphStore
from app.services.ingestion import IngestionService, entity_vector_id
from app.services.vector_store import CHUNK_NAMESPACE, ENTITY_NAMESPACE


class FakeLLM:
    def embed(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]


class FakeVectors:
    def __init__(self):
        self.store = {CHUNK_NAMESPACE: {}, ENTITY_NAMESPACE: {}}

    def upsert(self, records, namespace):
        self.store[namespace].update({r.id: r for r in records})

    def delete(self, ids, namespace):
        for vid in ids:
            self.store[namespace].pop(vid, None)


class FakeExtractor:
    """Atlas doc: Project Atlas -> Kestrel. Helix doc: Helix Team -> Kestrel."""

    def extract(self, text):
        name = "Project Atlas" if "Atlas" in text else "Helix Team"
        return ExtractionResult(
            entities=[ExtractedEntity(name=name, type="X", description=f"{name} fact."),
                      ExtractedEntity(name="Kestrel", type="TECHNOLOGY", description=f"Kestrel via {name}.")],
            relationships=[ExtractedRelationship(source=name, target="Kestrel", description="uses")],
        )


@pytest.fixture
def setup(tmp_path):
    settings = Settings(openai_api_key="x", pinecone_api_key="x", chunk_size=50, chunk_overlap=0)
    vectors, graph = FakeVectors(), NetworkXGraphStore(tmp_path / "graph.json")
    service = IngestionService(settings, FakeLLM(), vectors, graph, FakeExtractor(),
                               DocumentRegistry(tmp_path / "documents.json"))
    return service, vectors, graph


def test_delete_removes_only_that_documents_data(setup):
    service, vectors, graph = setup
    atlas = service.ingest("atlas.md", "Atlas depends on Kestrel.")
    helix = service.ingest("helix.md", "Helix built Kestrel.")

    result = service.delete_document(atlas.document_id)

    assert (result.entities_removed, result.entities_updated) == (1, 1)
    assert [d.document_id for d in service.list_documents()] == [helix.document_id]
    assert all(cid.startswith(helix.document_id) for cid in vectors.store[CHUNK_NAMESPACE])
    assert entity_vector_id("project atlas") not in vectors.store[ENTITY_NAMESPACE]
    assert graph.get_entity("project atlas") is None
    assert graph.get_entity("kestrel").description == "Kestrel via Helix Team."


def test_delete_unknown_document_raises(setup):
    service, _, _ = setup
    with pytest.raises(DocumentNotFoundError):
        service.delete_document("nope")
