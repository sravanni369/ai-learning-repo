"""
RAG Technique #04 — Reliable RAG
Category: Foundational | Type: Reliability / Grounding
Key Feature: Validation loop (relevance + grounding checks)
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Be grounded. If evidence is weak, retrieve again.",
)


@agent.tool
async def retrieve(query: str, k: int = 10) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, k)


def summarize(ctx: list[dict]) -> str:
    return "\n".join(c.get("content", "")[:200] for c in ctx)


async def is_relevant(question: str, ctx: list[dict]) -> bool:
    return await llm.yes_no(
        f"Is context relevant to: {question}\n\n{summarize(ctx)}"
    )


async def is_grounded(answer: str, ctx: list[dict]) -> bool:
    return await llm.yes_no(
        f"Is the answer fully supported by context?\nA: {answer}\nC: {summarize(ctx)}"
    )


def format_prompt(question: str, context: list[dict]) -> str:
    return f"Context:\n{summarize(context)}\n\nQuestion: {question}"


def refine_prompt(question: str, context: list[dict], draft: str) -> str:
    return (
        f"Context:\n{summarize(context)}\n\n"
        f"Previous answer (needs grounding):\n{draft}\n\n"
        f"Question: {question}\nProvide a fully grounded answer."
    )


async def run(question: str) -> str:
    ctx = await retrieve(question, k=10)

    if not await is_relevant(question, ctx):
        rewritten = await llm.rewrite(question)
        ctx = await retrieve(rewritten, k=15)

    draft = await agent.run(format_prompt(question, ctx))

    if not await is_grounded(draft, ctx):
        draft = await agent.run(refine_prompt(question, ctx, draft))

    return draft
