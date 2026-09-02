"""Streamlit UI for Talk to Doc.

Single-screen experience:
- Left sidebar: branding, upload, document list, Remove, New Chat.
- Main area: greeting + suggested questions, chat conversation, sources.
"""
from __future__ import annotations

import streamlit as st

from app.services.document_loader import is_supported
from app.services.rag import RagService


SUGGESTED_QUESTIONS = [
    "Summarize the document.",
    "What are the key points?",
    "What is the main conclusion?",
    "List any numbers, dates, or metrics mentioned.",
]

GREETING = (
    "Hi! Upload a document on the left, then ask me anything about it. "
    "I'll answer using only what's in your files."
)


# ---------------------- session state ----------------------
def _init_state() -> None:
    st.session_state.setdefault("messages", [])           # list[{"role","content","sources"}]
    st.session_state.setdefault("docs_loaded", False)
    st.session_state.setdefault("doc_count", 0)
    st.session_state.setdefault("processing", False)
    st.session_state.setdefault("error", None)
    st.session_state.setdefault("toast", None)
    st.session_state.setdefault("uploader_version", 0)   # bumps after ingest to clear uploader
    st.session_state.setdefault("last_ingested_ids", set())


def _get_rag() -> RagService:
    return _build_rag()


@st.cache_resource(show_spinner=False)
def _build_rag() -> RagService:
    return RagService()


# ---------------------- sidebar ----------------------
def _render_sidebar(rag: RagService) -> None:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.25rem 0 1rem 0;">
              <div style="font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em;">
                Talk to Doc
              </div>
              <div style="font-size: 0.85rem; color: #6b7280; margin-top: 2px;">
                Your documents. Your questions. Clear answers.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Upload Documents")
        # uploader_version in the key resets the widget after a successful ingest,
        # so the user can upload more files without manually clearing the picker.
        uploads = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "md", "markdown"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key=f"uploader::{st.session_state.uploader_version}",
        )

        if uploads and not st.session_state.processing:
            valid = [f for f in uploads if is_supported(f.name)]
            if valid:
                _ingest_files(rag, valid)

        docs = rag.list_documents()
        st.session_state.doc_count = len(docs)
        st.session_state.docs_loaded = st.session_state.docs_loaded or len(docs) > 0

        st.markdown("---")
        st.markdown(f"##### Documents ({len(docs)})")

        if not docs:
            st.caption("No documents yet.")
        else:
            for d in docs:
                cols = st.columns([0.72, 0.28])
                with cols[0]:
                    name = d["filename"]
                    if len(name) > 30:
                        name = name[:27] + "…"
                    st.markdown(f"📄 {name}")
                with cols[1]:
                    if st.button(
                        "Remove",
                        key=f"rm::{d['source_id']}",
                        use_container_width=True,
                    ):
                        rag.remove_document(d["source_id"])
                        st.session_state.messages = []
                        st.session_state.toast = f"Removed '{d['filename']}'."
                        st.rerun()

        st.markdown("---")
        if st.button("➕  New Chat", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.session_state.toast = "Started a new chat."
            st.rerun()


def _ingest_files(rag: RagService, files) -> None:
    st.session_state.processing = True
    st.session_state.error = None
    try:
        progress = st.progress(0.0, text="Processing document…")
        total = len(files)
        successes: list[str] = []
        failures: list[str] = []
        for i, f in enumerate(files):
            data = f.getvalue()
            result = rag.ingest(f.name, data)
            if result.get("ok"):
                successes.append(f.name)
            else:
                failures.append(f.name)
            progress.progress((i + 1) / total, text=f"Processing {i + 1}/{total}…")
        progress.empty()
        if successes:
            st.session_state.toast = (
                f"Added {len(successes)} document"
                f"{'s' if len(successes) != 1 else ''}: "
                + ", ".join(successes)
            )
            st.session_state.docs_loaded = True
        if failures:
            st.session_state.error = (
                f"Couldn't extract text from: {', '.join(failures)}."
            )
        # Bump uploader version so the file picker visually clears.
        st.session_state.uploader_version += 1
    except Exception:
        st.session_state.error = (
            "Couldn't process the document. Please check your connection and API keys."
        )
    finally:
        st.session_state.processing = False
        st.rerun()


# ---------------------- main area ----------------------
def _render_empty_state() -> None:
    st.markdown(
        """
        <div style="text-align:center; padding: 3.5rem 1rem 1rem 1rem;">
          <div style="font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em;">
            Talk to Doc
          </div>
          <div style="color:#6b7280; margin-top: 6px;">
            Your documents. Your questions. Clear answers.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='text-align:center; max-width: 720px; margin: 0 auto 1.5rem auto; "
        f"color:#374151;'>{GREETING}</div>",
        unsafe_allow_html=True,
    )

    # Suggested questions as clickable chips.
    cols = st.columns(len(SUGGESTED_QUESTIONS))
    for i, q in enumerate(SUGGESTED_QUESTIONS):
        with cols[i]:
            if st.button(q, use_container_width=True, key=f"sq::{i}"):
                if st.session_state.doc_count == 0:
                    st.session_state.error = "Upload a document first to ask questions."
                else:
                    st.session_state["pending_question"] = q
                st.rerun()


def _render_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for i, s in enumerate(sources, start=1):
            page_str = f" · p. {s.page}" if s.page and s.page > 0 else ""
            st.markdown(
                f"**{i}. {s.filename}**{page_str}\n\n"
                f"<span style='color:#6b7280; font-size:0.9rem;'>{s.snippet}</span>",
                unsafe_allow_html=True,
            )


def _render_chat() -> None:
    for msg in st.session_state.messages:
        role = msg["role"]
        avatar = "🧑" if role == "user" else "✨"
        with st.chat_message(role, avatar=avatar):
            st.markdown(msg["content"])
            if role == "assistant" and msg.get("sources"):
                _render_sources(msg["sources"])


def _ask_question(rag: RagService, prompt: str) -> None:
    # Append the user turn immediately for a snappy feel.
    st.session_state.messages.append({"role": "user", "content": prompt})

    # History fed in: previous turns only (current question is passed separately).
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m["role"] in ("user", "assistant")
    ][:-1]

    try:
        answer = rag.answer(prompt, history=history)
    except Exception:
        st.session_state.error = "I couldn't reach the AI service. Please try again in a moment."
        st.session_state.messages.pop()  # drop the user turn so they can retry
        st.rerun()
        return

    st.session_state.messages.append(
        {"role": "assistant", "content": answer.text, "sources": answer.sources}
    )


# ---------------------- entry point ----------------------
def main() -> None:
    st.set_page_config(
        page_title="Talk to Doc",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_state()

    try:
        rag = _get_rag()
    except Exception:
        st.error(
            "Setup incomplete: add your GROQ_API_KEY and GOOGLE_API_KEY to a .env "
            "file in the project root (see .env.example), then restart the app."
        )
        st.stop()

    _render_sidebar(rag)

    # Show + clear any pending transient messages.
    if st.session_state.error:
        st.warning(st.session_state.error)
        st.session_state.error = None
    if st.session_state.toast:
        st.success(st.session_state.toast)
        st.session_state.toast = None

    if not st.session_state.messages:
        _render_empty_state()
    else:
        _render_chat()

    placeholder = (
        "Ask anything about your documents…"
        if st.session_state.docs_loaded and st.session_state.doc_count > 0
        else "Upload a document to start chatting…"
    )
    prompt = st.chat_input(placeholder)
    pending = st.session_state.pop("pending_question", None)
    user_text = prompt or pending

    if user_text and user_text.strip():
        if st.session_state.doc_count == 0:
            st.session_state.error = "Please upload at least one document first."
        else:
            _ask_question(rag, user_text.strip())
        st.rerun()


if __name__ == "__main__":
    main()