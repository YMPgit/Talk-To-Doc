"""Central configuration for Talk to Doc.

All model names, dimensions, and tunables live here so the rest of the
application stays consistent.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Load .env once at import time.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


@dataclass
class Settings:
    # Google Gemini embeddings
    google_api_key: str = ""

    # Groq LLM
    groq_api_key: str = ""

    # Model names + dimensions (single source of truth)
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768  # Matryoshka truncation; same value used for docs and queries.

    groq_model: str = "openai/gpt-oss-120b"
    groq_max_tokens: int = 1024

    # Retrieval
    top_k: int = 6  # number of chunks to retrieve; not exposed in UI.

    # Chunking (not exposed in UI)
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Storage
    chroma_persist_dir: Path = field(default_factory=lambda: _PROJECT_ROOT / ".chroma")
    chroma_collection_name: str = "talk_to_doc"

    # Validation
    require_keys: bool = True


def get_settings() -> Settings:
    google_api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    groq_api_key = os.environ.get("GROQ_API_KEY", "").strip()

    settings = Settings(
        google_api_key=google_api_key,
        groq_api_key=groq_api_key,
    )

    if settings.require_keys:
        missing: List[str] = []
        if not settings.google_api_key:
            missing.append("GOOGLE_API_KEY")
        if not settings.groq_api_key:
            missing.append("GROQ_API_KEY")
        if missing:
            raise RuntimeError(
                "Missing required environment variables: "
                + ", ".join(missing)
                + ". Add them to your .env file (see .env.example)."
            )

    return settings


SETTINGS = get_settings()