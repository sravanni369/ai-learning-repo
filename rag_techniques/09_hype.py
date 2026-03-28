"""
RAG Technique #09 — HyPE (Hypothetical Prompt Embedding)
Category: Query Enhancement | Type: Prompt synthesis for retrieval
Key Feature: Prompt-style query expansion
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Use HyPE to align retrieval with task intent.",
)


@agent.tool
async def hype_text(question: str) -> str:
    """Generate short task-focused instructions while preserving intent."""
    return await llm.generate(
        "Create retrieval-oriented instructions for answering this question faithfully:\n"
        f"{question}"
    )


@agent.tool
async def search(query_like_text: str, k: int = 8) -> list[dict]:
    emb = await embedder.embed_query(query_like_text)
    return await db.match_chunks(emb, k)


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    expanded = await hype_text(question)
    ctx = await search(expanded, k=8)
    return await agent.run(format_prompt(question, ctx))
