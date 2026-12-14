from pydantic import BaseModel

from app.schemas.query import EntityOut, RelationshipOut


class EntityDegree(BaseModel):
    name: str
    type: str
    connections: int


class GraphStats(BaseModel):
    entities: int
    relationships: int
    most_connected: list[EntityDegree]


class EntityDetail(BaseModel):
    entity: EntityOut
    relationships: list[RelationshipOut]


class GraphNode(BaseModel):
    id: str
    name: str
    type: str
    description: str
    connections: int


class GraphEdge(BaseModel):
    source: str
    target: str
    description: str


class GraphData(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
