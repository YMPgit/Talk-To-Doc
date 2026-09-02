"""Embedding service using Google Gemini (gemini-embedding-001).

Single source of model name + dimensionality. The SAME model and SAME
output dimensionality are used for both document and query embeddings.
"""
from __future__ import annotations

from typing import List

from google import genai
from google.genai import types

from app.config import SETTINGS


class EmbeddingService:
    """Generates embeddings via Google GenAI."""

    def __init__(self) -> None:
        self._client = genai.Client(api_key=SETTINGS.google_api_key)
        self.model = SETTINGS.embedding_model
        self.dim = SETTINGS.embedding_dim

    def _config(self) -> types.EmbedContentConfig:
        # output_dimensionality must be identical for documents and queries.
        return types.EmbedContentConfig(
            output_dimensionality=self.dim,
            task_type="SEMANTIC_SIMILARITY",
        )

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts. Empty list -> empty list."""
        if not texts:
            return []
        # Gemini batch limit is generous but we chunk defensively.
        batch_size = 100
        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self._client.models.embed_content(
                model=self.model,
                contents=batch,
                config=self._config(),
            )
            for emb in response.embeddings:
                if emb.values is None:
                    raise RuntimeError("Embedding response missing values")
                all_embeddings.append(list(emb.values))
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query using RETRIEVAL_QUERY task type for best retrieval."""
        response = self._client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(
                output_dimensionality=self.dim,
                task_type="RETRIEVAL_QUERY",
            ),
        )
        if not response.embeddings or response.embeddings[0].values is None:
            raise RuntimeError("Query embedding response missing values")
        return list(response.embeddings[0].values)