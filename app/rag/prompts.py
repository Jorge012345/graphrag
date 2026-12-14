"""Prompt text and context formatting shared by both strategies."""

from app.schemas.query import EntityOut, RelationshipOut, SourceChunk

ANSWER_SYSTEM_PROMPT = """You answer questions using ONLY the context provided.
- If the context does not contain the answer, say you don't know. Do not guess.
- When you use a source passage, cite it as [1], [2], ...
- Be concise."""

NO_CONTEXT_ANSWER = "I couldn't find anything relevant in the uploaded documents."


def format_sources(sources: list[SourceChunk]) -> str:
    passages = "\n\n".join(f"[{i}] (from {s.source})\n{s.text}" for i, s in enumerate(sources, 1))
    return f"## Source passages\n{passages}"


def format_graph(entities: list[EntityOut], relationships: list[RelationshipOut]) -> str:
    entity_lines = "\n".join(f"- {e.name} ({e.type}): {e.description}" for e in entities)
    relation_lines = "\n".join(f"- {r.source} -> {r.target}: {r.description}" for r in relationships)
    return f"## Entities\n{entity_lines}\n\n## Relationships\n{relation_lines}"


def build_user_prompt(question: str, context: str) -> str:
    return f"{context}\n\n## Question\n{question}"
