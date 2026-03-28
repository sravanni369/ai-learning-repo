"""
RAG Technique #33 — Corrective RAG (CRAG)
Category: Advanced Architecture | Type: Corrective retrieval + fallback
Key Feature: Detect weak retrieval, rewrite query, merge with fallback sources
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Correct low-quality retrieval before answering.",
)

QUALITY_THRESHOLD = 0.6


async def retrieval_score(question: str, ctx: list[dict]) -> float:
    """LLM judge: score retrieval quality 0-1."""
    raw = await llm.score(
        f"Score retrieval quality 0.0–1.0.\n"
        f"Q: {question}\n"
        f"C: {chr(10).join(c.get('content','')[:200] for c in ctx)}"
    )
    return float(raw)


def merge(a: list[dict], b: list[dict]) -> list[dict]:
    seen, result = set(), []
    for item in a + b:
        key = item.get("id") or item.get("content", "")[:60]
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    ctx = await retriever.search(question, k=8)
    score = await retrieval_score(question, ctx)

    if score < QUALITY_THRESHOLD:
        q2 = await llm.rewrite_for_search(question)
        extra = await retriever.search(q2, k=12)
        ctx = merge(ctx, extra)

        # Optional: web fallback when KB is insufficient
        # ctx = merge(ctx, await web_search(q2))

    return await agent.run(format_prompt(question, ctx[:10]))
