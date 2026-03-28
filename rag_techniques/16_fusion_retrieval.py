"""
RAG Technique #16 — Fusion Retrieval
Category: Advanced Retrieval | Type: Hybrid / Fusion retrieval
Key Feature: Dense + BM25 fusion via RRF
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Use evidence. Prefer precise matches.",
)


@agent.tool
async def dense_search(query: str, k: int = 20) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await vector_db.search(q_emb, k=k)


@agent.tool
async def bm25_search(query: str, k: int = 20) -> list[dict]:
    return await search_engine.bm25(query, k=k)


def rrf(hits_a: list[dict], hits_b: list[dict], k: int = 10) -> list[dict]:
    """Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    id_to_hit: dict[str, dict] = {}

    for hits in (hits_a, hits_b):
        for rank, h in enumerate(hits, start=1):
            hid = h["id"]
            scores[hid] = scores.get(hid, 0.0) + 1.0 / (60 + rank)
            id_to_hit[hid] = h

    sorted_ids = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
    return [id_to_hit[i] for i in sorted_ids]


def hydrate_chunks(fused: list[dict]) -> list[dict]:
    """Already hydrated in this pattern — placeholder for lazy-load scenarios."""
    return fused


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    dense = await dense_search(question, k=20)
    sparse = await bm25_search(question, k=20)
    fused = rrf(dense, sparse, k=10)
    ctx = hydrate_chunks(fused)[:6]
    return await agent.run(format_prompt(question, ctx))
