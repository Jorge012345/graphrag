from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.dependencies import get_ingestion_service
from app.core.exceptions import UnsupportedDocumentError
from app.schemas.documents import (
    DeleteDocumentResponse,
    DocumentInfo,
    IngestResponse,
    TextDocumentRequest,
)
from app.services.ingestion import IngestionService

router = APIRouter(prefix="/documents", tags=["documents"])

ALLOWED_EXTENSIONS = {".txt", ".md"}


@router.post("", response_model=IngestResponse, status_code=201, summary="Upload a .txt or .md file")
async def upload_document(
    file: UploadFile = File(...),
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    filename = file.filename or "upload"
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise UnsupportedDocumentError(f"Only {sorted(ALLOWED_EXTENSIONS)} files are supported")
    try:
        text = (await file.read()).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsupportedDocumentError("File must be UTF-8 text") from exc

    # Ingestion is blocking I/O (OpenAI + Pinecone): keep it off the event loop.
    return await run_in_threadpool(service.ingest, filename, text)


@router.post("/text", response_model=IngestResponse, status_code=201, summary="Ingest raw text")
def ingest_text(
    body: TextDocumentRequest,
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    return service.ingest(body.title, body.text)


@router.get("", response_model=list[DocumentInfo], summary="List uploaded documents")
def list_documents(service: IngestionService = Depends(get_ingestion_service)) -> list[DocumentInfo]:
    return service.list_documents()


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete one document: its chunks, and the graph facts only it contributed",
)
def delete_document(
    document_id: str, service: IngestionService = Depends(get_ingestion_service)
) -> DeleteDocumentResponse:
    return service.delete_document(document_id)


@router.delete("", status_code=204, summary="Delete all documents, vectors and the graph")
def reset_documents(service: IngestionService = Depends(get_ingestion_service)) -> None:
    service.reset()
