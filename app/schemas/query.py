from typing import Literal

from pydantic import BaseModel, Field

Strategy = Literal["rag", "graphrag"]


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, examples=["Who leads the team that built the database Project Atlas depends on?"])
    top_k: int | None = Field(default=None, ge=1, le=20, description="Overrides TOP_K from settings")


class SourceChunk(BaseModel):
    id: str
    source: str
    text: str
    score: float | None = Field(default=None, description="Vector similarity (RAG only)")


class EntityOut(BaseModel):
    name: str
    type: str
    description: str


class RelationshipOut(BaseModel):
    source: str
    target: str
    description: str


class QueryResponse(BaseModel):
    strategy: Strategy
    question: str
    answer: str
    sources: list[SourceChunk]
    entities: list[EntityOut] = Field(default_factory=list)
    relationships: list[RelationshipOut] = Field(default_factory=list)
    elapsed_ms: int


class CompareResponse(BaseModel):
    question: str
    rag: QueryResponse
    graphrag: QueryResponse
