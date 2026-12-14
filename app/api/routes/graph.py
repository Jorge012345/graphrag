from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_graph_store
from app.schemas.graph import EntityDetail, GraphData, GraphStats
from app.services.graph_store import GraphStore, entity_key

router = APIRouter(prefix="/graph", tags=["graph"])


@router.get("/data", response_model=GraphData, summary="The full graph (used by the /graph viewer)")
def graph_data(graph: GraphStore = Depends(get_graph_store)) -> GraphData:
    return graph.export()


@router.get("/stats", response_model=GraphStats, summary="Size of the graph and its hub entities")
def graph_stats(graph: GraphStore = Depends(get_graph_store)) -> GraphStats:
    return graph.stats()


@router.get("/entities/{name}", response_model=EntityDetail, summary="An entity and its relationships")
def get_entity(name: str, graph: GraphStore = Depends(get_graph_store)) -> EntityDetail:
    key = entity_key(name)
    entity = graph.get_entity(key)
    if entity is None:
        raise HTTPException(status_code=404, detail=f"Entity '{name}' not found")
    return EntityDetail(entity=entity, relationships=graph.relationships_of(key))
