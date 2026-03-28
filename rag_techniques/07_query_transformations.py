"""
RAG Technique #07 — Query Transformations
Category: Query Enhancement | Type: Query rewriting / decomposition
Key Feature: Query rewriting + decomposition
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Rewrite queries without changing intent.",
)


@agent.tool
async def rewrite_query(query: str) -> list[str]:
    """Generate faithful rewrites + decomposed sub-queries."""
    return await llm.generate_list(
        f"Rewrite faithfully and decompose if needed: {query}"
    )


@agent.tool
async def search(query: str, k: int = 10) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, k)


def deduplicate(hits: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for h in hits:
        key = h.get("id") or h.get("content", "")[:60]
        if key not in seen:
            seen.add(key)
            unique.append(h)
    return unique


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    queries = [question] + await rewrite_query(question)

    hits = []
    for q in queries:
        hits.extend(await search(q, k=10))

    ctx = deduplicate(hits)[:8]
    return await agent.run(format_prompt(question, ctx))
