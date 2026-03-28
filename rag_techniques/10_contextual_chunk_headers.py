"""
RAG Technique #10 — Contextual Chunk Headers
Category: Context Enrichment | Type: Contextualization / Chunk augmentation
Key Feature: Document/section context prefixes
"""

from pydantic_ai import Agent


agent = Agent("openai:gpt-4o-mini", system_prompt="Use section-aware chunks.")


def add_header(chunk: str, title: str, heading_path: str) -> str:
    return f"This chunk is from '{title}' (section: {heading_path}).\n\n{chunk}"


def chunk_with_headings(text: str):
    """
    Yields (chunk_text, heading_path) tuples.
    Replace with your heading-aware parser (e.g., markdown / PDF outline).
    """
    for i, para in enumerate(text.split("\n\n")):
        yield para, f"section_{i}"


async def ingest(doc):
    for chunk, heading_path in chunk_with_headings(doc.text):
        await db.upsert_chunk(doc.id, add_header(chunk, doc.title, heading_path))


@agent.tool
async def search(query: str, k: int = 6) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, k)


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    ctx = await search(question, k=6)
    return await agent.run(format_prompt(question, ctx))
