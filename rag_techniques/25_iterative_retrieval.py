"""
RAG Technique #25 — Iterative Retrieval
Category: Iterative Retrieval | Type: Multi-step retrieval
Key Feature: Multi-round retrieve→analyze→retrieve loop until evidence is sufficient
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Iteratively retrieve until evidence is sufficient.",
)


@agent.tool
async def retrieve(query: str, k: int = 8) -> list[dict]:
    return await retriever.search(query, k=k)


def summarize(ctx: list[dict]) -> str:
    return "\n".join(c.get("content", "")[:300] for c in ctx)


async def followup_query(original: str, ctx: list[dict]) -> str | None:
    """Ask the LLM if another retrieval round is needed; returns None if done."""
    return await llm.generate_optional(
        "Given the question and context, propose ONE follow-up query if needed, "
        "or respond with DONE.\n"
        f"Q: {original}\nContext: {summarize(ctx)}"
    )


def deduplicate(hits: list[dict]) -> list[dict]:
    seen, result = set(), []
    for h in hits:
        key = h.get("id") or h.get("content", "")[:60]
        if key not in seen:
            seen.add(key)
            result.append(h)
    return result


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str, max_rounds: int = 3) -> str:
    ctx: list[dict] = []
    q = question

    for _ in range(max_rounds):
        ctx.extend(await retrieve(q, k=8))
        q2 = await followup_query(question, ctx)
        if not q2 or q2.strip().upper() == "DONE":
            break
        q = q2

    ctx = deduplicate(ctx)[:12]
    return await agent.run(format_prompt(question, ctx))
