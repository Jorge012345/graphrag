from datetime import datetime

from pydantic import BaseModel, Field


class TextDocumentRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200, examples=["company.md"])
    text: str = Field(min_length=1)


class IngestResponse(BaseModel):
    document_id: str
    source: str
    chunks: int
    entities: int = Field(description="Distinct entities extracted from this document")
    relationships: int = Field(description="Relationships extracted from this document")
    elapsed_ms: int


class DocumentInfo(BaseModel):
    document_id: str
    source: str
    chunks: int
    entities: int
    relationships: int
    ingested_at: datetime


class DeleteDocumentResponse(BaseModel):
    document_id: str
    source: str
    chunks_deleted: int
    entities_removed: int = Field(description="Entities that only this document mentioned")
    entities_updated: int = Field(description="Shared entities that lost this document's facts")
