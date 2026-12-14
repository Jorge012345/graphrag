"""Browser page that draws the knowledge graph. Not part of the JSON API."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

STATIC_DIR = Path(__file__).resolve().parents[2] / "static"

router = APIRouter(include_in_schema=False)


@router.get("/graph")
def graph_viewer() -> FileResponse:
    return FileResponse(STATIC_DIR / "graph.html")
