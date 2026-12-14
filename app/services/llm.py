"""Thin wrapper around the OpenAI SDK: embeddings and chat completions."""

from collections.abc import Sequence

from openai import OpenAI

from app.core.config import Settings


class LLMClient:
    _EMBED_BATCH_SIZE = 100

    def __init__(self, settings: Settings) -> None:
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._chat_model = settings.openai_chat_model
        self._embedding_model = settings.openai_embedding_model
        self._embedding_dimension = settings.embedding_dimension
        self._temperature = settings.openai_temperature

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._EMBED_BATCH_SIZE):
            response = self._client.embeddings.create(
                model=self._embedding_model,
                input=list(texts[start : start + self._EMBED_BATCH_SIZE]),
                dimensions=self._embedding_dimension,
            )
            vectors.extend(item.embedding for item in response.data)
        return vectors

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def chat(self, system: str, user: str, *, json_mode: bool = False) -> str:
        params: dict = {
            "model": self._chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self._temperature is not None:
            params["temperature"] = self._temperature
        if json_mode:
            params["response_format"] = {"type": "json_object"}

        response = self._client.chat.completions.create(**params)
        return response.choices[0].message.content or ""
