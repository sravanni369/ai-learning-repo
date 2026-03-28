"""
RAG Technique #02 — Basic RAG
Category: Foundational | Type: Standard RAG
Key Feature: Top-k retrieval + prompt augmentation
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Answer using ONLY the provided context. Cite sources.",
)


@agent.tool
async def search_knowledge_base(query: str, limit: int = 5) -> list[dict]:
    """Vector search over embedded chunks."""
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, limit)


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    ctx = await search_knowledge_base(question, limit=5)
    return await agent.run(format_prompt(question, ctx))
