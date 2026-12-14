from app.services.graph_store import NetworkXGraphStore, entity_key


def build_store(tmp_path) -> NetworkXGraphStore:
    """Atlas -> Kestrel -> Helix Team -> Priya Nair: a 3-hop chain spread across chunks."""
    store = NetworkXGraphStore(tmp_path / "graph.json")
    store.add_entity("Project Atlas", "project", "Flood forecasting platform.", "c1")
    store.add_entity("Kestrel", "technology", "Time-series database.", "c1")
    store.add_entity("Helix Team", "team", "Data infrastructure team.", "c2")
    store.add_entity("Priya Nair", "person", "Leads the Helix Team.", "c3")
    store.add_relationship("Project Atlas", "Kestrel", "Atlas depends on Kestrel.", "c1")
    store.add_relationship("Helix Team", "Kestrel", "Helix built Kestrel.", "c2")
    store.add_relationship("Priya Nair", "Helix Team", "Priya leads Helix.", "c3")
    return store


def test_entity_names_are_normalised():
    assert entity_key("  Project   ATLAS ") == "project atlas"


def test_duplicate_entities_merge(tmp_path):
    store = build_store(tmp_path)
    store.add_entity("project atlas", "project", "Flood forecasting platform.", "c1")

    assert store.stats().entities == 4


def test_relationship_to_unknown_entity_is_ignored(tmp_path):
    store = build_store(tmp_path)

    assert store.add_relationship("Project Atlas", "Nobody", "unknown", "c9") is False
    assert store.stats().relationships == 3


def test_neighborhood_respects_hops(tmp_path):
    store = build_store(tmp_path)

    one_hop = store.neighborhood(["project atlas"], hops=1, max_relationships=10)
    three_hops = store.neighborhood(["project atlas"], hops=3, max_relationships=10)

    assert {e.name for e in one_hop.entities} == {"Project Atlas", "Kestrel"}
    assert "Priya Nair" in {e.name for e in three_hops.entities}
    assert set(three_hops.chunk_ids) == {"c1", "c2", "c3"}
    assert three_hops.chunk_ids[0] == "c1"  # the seed's own chunk ranks first


def test_unknown_seed_returns_empty_context(tmp_path):
    context = build_store(tmp_path).neighborhood(["missing"], hops=2, max_relationships=10)

    assert context.entities == [] and context.chunk_ids == []


def test_graph_survives_restart(tmp_path):
    build_store(tmp_path).save()
    reloaded = NetworkXGraphStore(tmp_path / "graph.json")

    assert reloaded.stats().entities == 4
    assert reloaded.stats().relationships == 3


def test_remove_chunks_deletes_orphans_and_keeps_shared_entities(tmp_path):
    store = build_store(tmp_path)
    store.add_entity("Kestrel", "technology", "Maintained by Sofia.", "c4")  # Kestrel also in c4

    removal = store.remove_chunks({"c1"})

    assert removal.removed == ["project atlas"]
    assert removal.updated == ["kestrel"]
    assert store.get_entity("kestrel").description == "Maintained by Sofia."
    assert store.stats().relationships == 2  # Atlas -> Kestrel is gone


def test_legacy_graph_file_is_upgraded(tmp_path):
    import json

    path = tmp_path / "graph.json"
    path.write_text(json.dumps({
        "nodes": [{"key": "kestrel", "name": "Kestrel", "type": "TECHNOLOGY",
                   "descriptions": ["A database."], "chunk_ids": ["c1"]}],
        "edges": [],
    }))

    store = NetworkXGraphStore(path)

    assert store.get_entity("kestrel").description == "A database."
    assert store.remove_chunks({"c1"}).removed == ["kestrel"]
