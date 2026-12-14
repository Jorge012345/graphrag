import asyncio

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from app.api.dependencies import get_graph_rag, get_traditional_rag
from app.rag.graph_rag import GraphRAG
from app.rag.traditional import TraditionalRAG
from app.schemas.query import CompareResponse, QueryRequest, QueryResponse

router = APIRouter(prefix="/query", tags=["query"])


@router.post("/rag", response_model=QueryResponse, summary="Answer with traditional (vector-only) RAG")
def query_rag(body: QueryRequest, rag: TraditionalRAG = Depends(get_traditional_rag)) -> QueryResponse:
    return rag.answer(body.question, body.top_k)


@router.post("/graphrag", response_model=QueryResponse, summary="Answer with GraphRAG")
def query_graphrag(body: QueryRequest, graph_rag: GraphRAG = Depends(get_graph_rag)) -> QueryResponse:
    return graph_rag.answer(body.question, body.top_k)


@router.post("/compare", response_model=CompareResponse, summary="Run both strategies side by side")
async def compare(
    body: QueryRequest,
    rag: TraditionalRAG = Depends(get_traditional_rag),
    graph_rag: GraphRAG = Depends(get_graph_rag),
) -> CompareResponse:
    rag_result, graph_result = await asyncio.gather(
        run_in_threadpool(rag.answer, body.question, body.top_k),
        run_in_threadpool(graph_rag.answer, body.question, body.top_k),
    )
    return CompareResponse(question=body.question, rag=rag_result, graphrag=graph_result)
