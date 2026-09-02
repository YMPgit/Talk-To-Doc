"""ChromaDB vector store wrapper.

Persists a single collection across sessions. Each document gets a unique
source_id so we can list, delete, and clear per-file without touching the
rest of the collection.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Dict, List

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import SETTINGS
from app.services.document_loader import TextChunk
from app.services.embeddings import EmbeddingService


@dataclass
class RetrievedChunk:
    text: str
    source_id: str
    filename: str
    page: int
    chunk_index: int


class VectorStore:
    """Thin wrapper around a persistent ChromaDB collection."""

    def __init__(self, embeddings: EmbeddingService) -> None:
        SETTINGS.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(SETTINGS.chroma_persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=SETTINGS.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embeddings = embeddings

    # ---- ingestion ----
    def add_document(
        self,
        source_id: str,
        filename: str,
        chunks: List[TextChunk],
    ) -> int:
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        vectors = self._embeddings.embed_texts(texts)
        ids = [f"{source_id}:{c.chunk_index}" for c in chunks]
        metadatas: List[Dict] = [
            {
                "source_id": source_id,
                "filename": filename,
                "page": c.page,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]
        self._collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)
        return len(chunks)

    # ---- retrieval ----
    def query(self, question: str, top_k: int) -> List[RetrievedChunk]:
        query_vector = self._embeddings.embed_query(question)
        result = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
        )
        if not result or not result["ids"]:
            return []

        hits: List[RetrievedChunk] = []
        ids = result["ids"][0]
        docs = result["documents"][0] if result["documents"] else [""] * len(ids)
        metas = result["metadatas"][0] if result["metadatas"] else [{}] * len(ids)
        for _id, doc, meta in zip(ids, docs, metas):
            hits.append(
                RetrievedChunk(
                    text=doc,
                    source_id=meta.get("source_id", ""),
                    filename=meta.get("filename", ""),
                    page=int(meta.get("page", 0) or 0),
                    chunk_index=int(meta.get("chunk_index", 0) or 0),
                )
            )
        return hits

    # ---- listing / deletion ----
    def list_documents(self) -> List[Dict[str, str]]:
        """Return one entry per unique document currently stored."""
        result = self._collection.get(include=["metadatas"])
        seen: Dict[str, Dict[str, str]] = {}
        if result and result["metadatas"]:
            for meta in result["metadatas"]:
                sid = meta.get("source_id", "")
                if sid and sid not in seen:
                    seen[sid] = {
                        "source_id": sid,
                        "filename": meta.get("filename", "Unknown"),
                    }
        return list(seen.values())

    def remove_document(self, source_id: str) -> None:
        result = self._collection.get(where={"source_id": source_id}, include=[])
        if result and result["ids"]:
            self._collection.delete(ids=result["ids"])

    def clear_all(self) -> None:
        self._client.delete_collection(SETTINGS.chroma_collection_name)
        self._collection = self._client.get_or_create_collection(
            name=SETTINGS.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def new_source_id() -> str:
        return uuid.uuid4().hex