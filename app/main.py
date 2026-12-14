import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.dependencies import get_graph_store, get_vector_store
from app.api.routes import documents, graph, query, viewer
from app.core.config import get_settings
from app.core.exceptions import AppError

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Connect at startup so bad keys or a missing index fail now, not on the first request.
    get_vector_store()
    get_graph_store()
    yield


app = FastAPI(
    title=settings.app_name,
    description=(
        "Upload documents, then ask questions with traditional RAG or GraphRAG and compare.\n\n"
        "**Visual graph viewer:** [open /graph](/graph) (opens in the browser, not part of the JSON API)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(AppError)
async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok"}


API_PREFIX = "/api/v1"
app.include_router(documents.router, prefix=API_PREFIX)
app.include_router(query.router, prefix=API_PREFIX)
app.include_router(graph.router, prefix=API_PREFIX)
app.include_router(viewer.router)
