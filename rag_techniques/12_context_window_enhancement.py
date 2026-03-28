"""
RAG Technique #12 — Context Window Enhancement
Category: Context Enrichment | Type: Sliding-window / Neighbor expansion
Key Feature: Neighbor expansion
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Use neighbor chunks for coherence.",
)


@agent.tool
async def search_hits(query: str, k: int = 4) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, k)


@agent.tool
async def fetch_neighbors(doc_id: str, pos: int, window: int = 1) -> list[str]:
    """Fetch previous/next chunks around a hit."""
    return await db.get_chunk_window(doc_id, pos, window)


def deduplicate(items: list) -> list:
    seen, result = set(), []
    for item in items:
        key = item if isinstance(item, str) else item.get("content", "")[:60]
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def format_prompt(question: str, context: list) -> str:
    ctx_text = "\n\n".join(c if isinstance(c, str) else c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    hits = await search_hits(question, k=4)

    ctx = []
    for h in hits:
        ctx.extend(await fetch_neighbors(h["doc_id"], h["pos"], window=1))

    ctx = deduplicate(ctx)[:10]
    return await agent.run(format_prompt(question, ctx))
