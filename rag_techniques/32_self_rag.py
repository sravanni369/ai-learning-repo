"""
RAG Technique #32 — Self-RAG
Category: Advanced Architecture | Type: Self-critique + retrieval decision
Key Feature: Decide whether to retrieve, then verify groundedness before finalizing
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Decide when to retrieve; verify groundedness.",
)


def summarize(ctx: list[dict]) -> str:
    return "\n".join(c.get("content", "")[:300] for c in ctx)


async def should_retrieve(question: str) -> bool:
    """Skip retrieval for factual / common-knowledge questions."""
    return await llm.yes_no(f"Do we need external documents to answer accurately? {question}")


async def grounded(answer: str, ctx: list[dict]) -> bool:
    return await llm.yes_no(
        f"Is the answer fully supported by context?\n"
        f"A: {answer}\nC: {summarize(ctx)}"
    )


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    if not await should_retrieve(question):
        # Answer from parametric knowledge — no retrieval needed
        return await agent.run(question)

    ctx = await retriever.search(question, k=8)
    draft = await agent.run(format_prompt(question, ctx))

    if not await grounded(draft, ctx):
        # Re-retrieve with a rewritten query for better grounding
        rewritten = await llm.rewrite(question)
        ctx2 = await retriever.search(rewritten, k=12)
        draft = await agent.run(format_prompt(question, ctx2))

    return draft
