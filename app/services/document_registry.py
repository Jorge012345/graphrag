"""Which documents have been ingested. Persisted to a small JSON file.

Like the graph file, this suits a single API process; a multi-instance deployment would
keep it in a database table instead.
"""

import json
import threading
from pathlib import Path

from app.schemas.documents import DocumentInfo


class DocumentRegistry:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._documents = self._load()

    def upsert(self, document: DocumentInfo) -> None:
        with self._lock:
            self._documents[document.document_id] = document
            self._save()

    def get(self, document_id: str) -> DocumentInfo | None:
        with self._lock:
            return self._documents.get(document_id)

    def list(self) -> list[DocumentInfo]:
        with self._lock:
            return sorted(self._documents.values(), key=lambda d: d.ingested_at)

    def remove(self, document_id: str) -> None:
        with self._lock:
            self._documents.pop(document_id, None)
            self._save()

    def clear(self) -> None:
        with self._lock:
            self._documents.clear()
            self._save()

    def _load(self) -> dict[str, DocumentInfo]:
        if not self._path.exists():
            return {}
        rows = json.loads(self._path.read_text(encoding="utf-8"))
        return {row["document_id"]: DocumentInfo.model_validate(row) for row in rows}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        rows = [d.model_dump(mode="json") for d in self._documents.values()]
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._path)
