"""RAG orchestrator: ties retrieval and generation together."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app.config import SETTINGS
from app.services.document_loader import TextChunk, load_document, split_chunks
from app.services.embeddings import EmbeddingService
from app.services.llm import LLMService
from app.services.vector_store import RetrievedChunk, VectorStore


@dataclass
class Source:
    filename: str
    page: int
    snippet: str


@dataclass
class Answer:
    text: str
    sources: List[Source]


class RagService:
    """Coordinates document ingestion, retrieval, and answer generation."""

    def __init__(self) -> None:
        self.embeddings = EmbeddingService()
        self.store = VectorStore(self.embeddings)
        self.llm = LLMService()

    # ---- ingestion ----
    def ingest(self, filename: str, data: bytes) -> dict:
        """Load, chunk, embed, and store a document. Returns a status dict."""
        pages = load_document(filename, data)
        if not pages:
            return {"ok": False, "reason": "empty"}
        chunks = split_chunks(
            pages,
            chunk_size=SETTINGS.chunk_size,
            chunk_overlap=SETTINGS.chunk_overlap,
        )
        if not chunks:
            return {"ok": False, "reason": "empty"}
        source_id = VectorStore.new_source_id()
        n = self.store.add_document(source_id, filename, chunks)
        return {"ok": True, "source_id": source_id, "chunks": n, "filename": filename}

    def list_documents(self) -> List[dict]:
        return self.store.list_documents()

    def remove_document(self, source_id: str) -> None:
        self.store.remove_document(source_id)

    # ---- QA ----
    def answer(self, question: str, history: List[dict]) -> Answer:
        retrieved: List[RetrievedChunk] = self.store.query(question, top_k=SETTINGS.top_k)
        context_blocks = [
            f"[Source: {c.filename}, page {c.page if c.page > 0 else 'n/a'}]\n{c.text}"
            for c in retrieved
        ]
        text = self.llm.generate(question, context_blocks, history=history)

        # Build compact, user-facing sources: one per distinct file, with the
        # most relevant snippet.
        sources: List[Source] = []
        seen_files: dict[str, int] = {}
        for c in retrieved:
            if c.filename in seen_files:
                continue
            seen_files[c.filename] = c.page
            snippet = c.text.strip()
            if len(snippet) > 220:
                snippet = snippet[:220].rstrip() + "…"
            sources.append(Source(filename=c.filename, page=c.page, snippet=snippet))
        return Answer(text=text, sources=sources)