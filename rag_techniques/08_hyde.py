"""
RAG Technique #08 — HyDE (Hypothetical Document Embedding)
Category: Query Enhancement | Type: Query-to-document synthesis
Key Feature: Synthetic document embedding
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Use HyDE to improve retrieval.",
)


@agent.tool
async def hyde_document(question: str) -> str:
    """Generate a hypothetical passage that would answer the question."""
    return await llm.generate(f"Write a concise passage answering: {question}")


@agent.tool
async def search_by_text(text: str, k: int = 8) -> list[dict]:
    emb = await embedder.embed_query(text)
    return await db.match_chunks(emb, k)


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    hypo = await hyde_document(question)
    ctx = await search_by_text(hypo, k=8)
    return await agent.run(format_prompt(question, ctx))
