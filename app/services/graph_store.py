"""Knowledge graph storage.

`GraphStore` is the interface the rest of the app depends on. `NetworkXGraphStore` is an
in-memory graph persisted to a JSON file, which is plenty for a demo. Running several API
instances needs a shared graph database: write a `Neo4jGraphStore` with the same methods
and swap it in `app/api/dependencies.py`.

Every node and edge keeps `mentions`: {chunk_id: description}. Knowing which chunk said what
is what lets us delete one document and remove exactly the facts it contributed.
"""

import json
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import networkx as nx

from app.schemas.graph import EntityDegree, GraphData, GraphEdge, GraphNode, GraphStats
from app.schemas.query import EntityOut, RelationshipOut

_MAX_DESCRIPTIONS = 5


def entity_key(name: str) -> str:
    """Canonical id for an entity name: 'Project  Atlas' and 'project atlas' are the same node."""
    return " ".join(name.split()).lower()


@dataclass(frozen=True)
class GraphContext:
    entities: list[EntityOut]
    relationships: list[RelationshipOut]
    chunk_ids: list[str]  # most relevant first


@dataclass(frozen=True)
class GraphRemoval:
    removed: list[str]  # entity keys that no longer have any source
    updated: list[str]  # entity keys that lost some facts but still exist


class GraphStore(Protocol):
    def add_entity(self, name: str, entity_type: str, description: str, chunk_id: str) -> str: ...
    def add_relationship(self, source: str, target: str, description: str, chunk_id: str) -> bool: ...
    def remove_chunks(self, chunk_ids: set[str]) -> GraphRemoval: ...
    def get_entity(self, key: str) -> EntityOut | None: ...
    def relationships_of(self, key: str) -> list[RelationshipOut]: ...
    def neighborhood(self, seed_keys: list[str], hops: int, max_relationships: int) -> GraphContext: ...
    def stats(self, top: int = 10) -> GraphStats: ...
    def export(self) -> GraphData: ...
    def save(self) -> None: ...
    def clear(self) -> None: ...


class NetworkXGraphStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._graph = self._load()

    # ---- writes -------------------------------------------------------------------------

    def add_entity(self, name: str, entity_type: str, description: str, chunk_id: str) -> str:
        key = entity_key(name)
        if not key:
            return key
        with self._lock:
            if key not in self._graph:
                self._graph.add_node(key, name=name.strip(), type=entity_type.upper(), mentions={})
            _add_mention(self._graph.nodes[key]["mentions"], chunk_id, description)
        return key

    def add_relationship(self, source: str, target: str, description: str, chunk_id: str) -> bool:
        """Link two existing entities. Returns False when either end is unknown."""
        source_key, target_key = entity_key(source), entity_key(target)
        with self._lock:
            if source_key == target_key or not (
                source_key in self._graph and target_key in self._graph
            ):
                return False
            if not self._graph.has_edge(source_key, target_key):
                self._graph.add_edge(source_key, target_key, mentions={})
            _add_mention(self._graph.edges[source_key, target_key]["mentions"], chunk_id, description)
        return True

    def remove_chunks(self, chunk_ids: set[str]) -> GraphRemoval:
        """Forget everything these chunks contributed. Nodes and edges left with no source are deleted."""
        with self._lock:
            for source, target, data in list(self._graph.edges(data=True)):
                if _drop_mentions(data["mentions"], chunk_ids) and not data["mentions"]:
                    self._graph.remove_edge(source, target)

            removed, updated = [], []
            for key, data in list(self._graph.nodes(data=True)):
                if not _drop_mentions(data["mentions"], chunk_ids):
                    continue
                if data["mentions"]:
                    updated.append(key)
                else:
                    self._graph.remove_node(key)  # also removes its remaining edges
                    removed.append(key)
            return GraphRemoval(removed=removed, updated=updated)

    def clear(self) -> None:
        with self._lock:
            self._graph.clear()
            self.save()

    # ---- reads --------------------------------------------------------------------------

    def get_entity(self, key: str) -> EntityOut | None:
        with self._lock:
            return self._entity_out(key) if key in self._graph else None

    def relationships_of(self, key: str) -> list[RelationshipOut]:
        with self._lock:
            if key not in self._graph:
                return []
            edges = [*self._graph.out_edges(key, data=True), *self._graph.in_edges(key, data=True)]
            return [self._relationship_out(s, t, d) for s, t, d in edges]

    def neighborhood(self, seed_keys: list[str], hops: int, max_relationships: int) -> GraphContext:
        """Entities within `hops` of the seeds, the strongest relationships between them,
        and the chunks those facts came from, ranked by how often they back them."""
        with self._lock:
            seeds = list(dict.fromkeys(k for k in seed_keys if k in self._graph))
            undirected = self._graph.to_undirected(as_view=True)

            nodes: set[str] = set()
            for seed in seeds:
                nodes.update(nx.single_source_shortest_path_length(undirected, seed, cutoff=hops))

            seed_set = set(seeds)
            edges = sorted(
                self._graph.subgraph(nodes).edges(data=True),
                key=lambda e: (e[0] in seed_set or e[1] in seed_set, len(e[2]["mentions"])),
                reverse=True,
            )[:max_relationships]

            chunk_scores: Counter[str] = Counter()
            for seed in seeds:
                chunk_scores.update({c: 2 for c in self._graph.nodes[seed]["mentions"]})
            for _, _, data in edges:
                chunk_scores.update(data["mentions"].keys())

            ordered_nodes = [*seeds, *sorted(nodes - seed_set)]
            return GraphContext(
                entities=[self._entity_out(k) for k in ordered_nodes],
                relationships=[self._relationship_out(s, t, d) for s, t, d in edges],
                chunk_ids=[chunk for chunk, _ in chunk_scores.most_common()],
            )

    def stats(self, top: int = 10) -> GraphStats:
        with self._lock:
            degrees = sorted(self._graph.degree, key=lambda item: item[1], reverse=True)[:top]
            return GraphStats(
                entities=self._graph.number_of_nodes(),
                relationships=self._graph.number_of_edges(),
                most_connected=[
                    EntityDegree(
                        name=self._graph.nodes[k]["name"],
                        type=self._graph.nodes[k]["type"],
                        connections=degree,
                    )
                    for k, degree in degrees
                ],
            )

    def export(self) -> GraphData:
        """The whole graph, for visualisation."""
        with self._lock:
            degrees = dict(self._graph.degree)
            return GraphData(
                nodes=[
                    GraphNode(
                        id=key,
                        name=data["name"],
                        type=data["type"],
                        description=_describe(data["mentions"]),
                        connections=degrees[key],
                    )
                    for key, data in self._graph.nodes(data=True)
                ],
                edges=[
                    GraphEdge(source=s, target=t, description=_describe(data["mentions"]))
                    for s, t, data in self._graph.edges(data=True)
                ],
            )

    # ---- persistence --------------------------------------------------------------------

    def save(self) -> None:
        with self._lock:
            payload = {
                "nodes": [{"key": k, **data} for k, data in self._graph.nodes(data=True)],
                "edges": [
                    {"source": s, "target": t, **data} for s, t, data in self._graph.edges(data=True)
                ],
            }
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._path)  # atomic: never leaves a half-written file

    def _load(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        if not self._path.exists():
            return graph
        payload = json.loads(self._path.read_text(encoding="utf-8"))
        for node in payload["nodes"]:
            graph.add_node(node.pop("key"), **_upgrade_legacy(node))
        for edge in payload["edges"]:
            graph.add_edge(edge.pop("source"), edge.pop("target"), **_upgrade_legacy(edge))
        return graph

    # ---- helpers ------------------------------------------------------------------------

    def _entity_out(self, key: str) -> EntityOut:
        node = self._graph.nodes[key]
        return EntityOut(name=node["name"], type=node["type"], description=_describe(node["mentions"]))

    def _relationship_out(self, source: str, target: str, data: dict) -> RelationshipOut:
        return RelationshipOut(
            source=self._graph.nodes[source]["name"],
            target=self._graph.nodes[target]["name"],
            description=_describe(data["mentions"]),
        )


def _add_mention(mentions: dict[str, str], chunk_id: str, description: str) -> None:
    if not mentions.get(chunk_id):
        mentions[chunk_id] = description.strip()


def _drop_mentions(mentions: dict[str, str], chunk_ids: set[str]) -> bool:
    """Remove the given chunks from `mentions`. Returns True if anything was removed."""
    stale = mentions.keys() & chunk_ids
    for chunk_id in stale:
        del mentions[chunk_id]
    return bool(stale)


def _describe(mentions: dict[str, str]) -> str:
    unique = dict.fromkeys(d for d in mentions.values() if d)
    return " ".join(list(unique)[:_MAX_DESCRIPTIONS])


def _upgrade_legacy(attrs: dict) -> dict:
    """Graphs saved by the first version kept descriptions and chunk_ids as separate lists.
    Pair them up best-effort; re-uploading the documents gives exact attribution."""
    if "mentions" in attrs:
        return attrs
    chunk_ids = attrs.pop("chunk_ids", [])
    descriptions = attrs.pop("descriptions", [])
    mentions = dict.fromkeys(chunk_ids, "")
    mentions.update(zip(chunk_ids, descriptions))
    return {**attrs, "mentions": mentions}
