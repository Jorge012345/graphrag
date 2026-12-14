"""Use the LLM to turn a chunk of text into entities and relationships (the graph's raw material)."""

import logging

from pydantic import BaseModel, ValidationError

from app.services.llm import LLMClient

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """You build a knowledge graph from text.
Extract the important entities and the relationships between them.

Return JSON exactly in this shape:
{
  "entities": [
    {"name": "...", "type": "PERSON|ORGANIZATION|TEAM|LOCATION|PROJECT|PRODUCT|TECHNOLOGY|EVENT|CONCEPT", "description": "one sentence about the entity, based only on the text"}
  ],
  "relationships": [
    {"source": "entity name", "target": "entity name", "description": "one sentence explaining how source relates to target"}
  ]
}

Rules:
- Use the most complete name for each entity (e.g. "Project Atlas", not "Atlas" or "the project").
- Every relationship's source and target must appear in "entities".
- Only use facts stated in the text. Do not invent anything."""


class ExtractedEntity(BaseModel):
    name: str
    type: str = "CONCEPT"
    description: str = ""


class ExtractedRelationship(BaseModel):
    source: str
    target: str
    description: str = ""


class ExtractionResult(BaseModel):
    entities: list[ExtractedEntity] = []
    relationships: list[ExtractedRelationship] = []


class EntityExtractor:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def extract(self, text: str) -> ExtractionResult:
        raw = self._llm.chat(EXTRACTION_PROMPT, text, json_mode=True)
        try:
            return ExtractionResult.model_validate_json(raw)
        except ValidationError:
            logger.warning("Could not parse extraction output; skipping chunk")
            return ExtractionResult()
