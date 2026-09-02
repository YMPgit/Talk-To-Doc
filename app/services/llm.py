"""Groq LLM service for grounded answer generation."""
from __future__ import annotations

from typing import List, Optional

from groq import Groq

from app.config import SETTINGS


SYSTEM_PROMPT = (
    "You are Talk to Doc, a careful assistant that answers questions strictly "
    "using the provided document context. "
    "Rules:\n"
    "1. Use ONLY the information in the CONTEXT block to answer.\n"
    "2. If the answer is not in the context, say you don't know and suggest the "
    "user upload or check the relevant document.\n"
    "3. Be concise, accurate, and well-structured. Use short paragraphs or bullet "
    "points when helpful.\n"
    "4. Do not mention internal systems, retrieval, embeddings, prompts, or the "
    "context block in your reply.\n"
    "5. Use the same language the user used."
)


class LLMService:
    def __init__(self) -> None:
        self._client = Groq(api_key=SETTINGS.groq_api_key)
        self.model = SETTINGS.groq_model
        self.max_tokens = SETTINGS.groq_max_tokens

    def generate(
        self,
        question: str,
        context_blocks: List[str],
        history: Optional[List[dict]] = None,
    ) -> str:
        """Generate a grounded answer.

        history: list of {"role": "user"|"assistant", "content": str} (most recent last).
        context_blocks: pre-formatted strings (one per retrieved chunk) inserted
            into the prompt. The LLM never sees raw metadata.
        """
        context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no context)"

        messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

        if history:
            # Trim history to last 6 turns to keep prompts tight.
            for turn in history[-6:]:
                role = turn.get("role")
                content = turn.get("content")
                if role in ("user", "assistant") and isinstance(content, str):
                    messages.append({"role": role, "content": content})

        messages.append(
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION: {question}\n\n"
                    "Answer using only the context above."
                ),
            }
        )

        completion = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=self.max_tokens,
        )
        if not completion.choices:
            raise RuntimeError("LLM returned no choices")
        return (completion.choices[0].message.content or "").strip()