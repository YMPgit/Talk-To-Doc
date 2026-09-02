"""End-to-end smoke test for the RAG pipeline.

Run with: python smoke_test.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Ensure a clean store each run.
chroma = ROOT / ".chroma"
if chroma.exists():
    shutil.rmtree(chroma)

# Build a small fact-rich test document.
TEST_TEXT = (
    "The company is called Acme Corp. "
    "The company's revenue in 2025 was $25 million. "
    "The CEO is Jane Smith. "
    "The company is headquartered in Toronto, Canada. "
    "In 2024, revenue was $18 million. "
    "The company has 120 employees as of June 2025."
)
testfile = ROOT / "test_doc.txt"
testfile.write_text(TEST_TEXT, encoding="utf-8")

print("--- Starting RAG smoke test ---")
from app.services.rag import RagService

rag = RagService()

result = rag.ingest("test_doc.txt", testfile.read_bytes())
print("INGEST:", result)

q1 = "What was the company's revenue in 2025?"
ans1 = rag.answer(q1, history=[])
print(f"\nQ: {q1}")
print("A:", ans1.text)
print("SOURCES:", [(s.filename, s.page, s.snippet) for s in ans1.sources])

assert "25" in ans1.text and ("million" in ans1.text.lower() or "$" in ans1.text), \
    f"Expected $25 million in answer, got: {ans1.text}"
print("PASS: revenue question answered correctly")

q2 = "Who is the CEO?"
ans2 = rag.answer(q2, history=[
    {"role": "user", "content": q1},
    {"role": "assistant", "content": ans1.text},
])
print(f"\nQ: {q2}")
print("A:", ans2.text)
assert "Jane" in ans2.text, f"Expected Jane in answer, got: {ans2.text}"
print("PASS: CEO question answered correctly")

# Cleanup
testfile.unlink(missing_ok=True)
if chroma.exists():
    shutil.rmtree(chroma)
print("\nAll RAG tests passed.")