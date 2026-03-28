"""
RAG Technique #24 — Adaptive Retrieval
Category: Iterative Techniques | Type: Routing / Strategy selection
Key Feature: Route queries to different retrieval strategies by intent/domain
"""

from pydantic_ai import Agent
from enum import Enum


class QueryKind(str, Enum):
    POLICY = "policy"
    TROUBLESHOOT = "troubleshoot"
    DEFINITION = "definition"
    OTHER = "other"


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Route queries to the best retrieval strategy.",
)


async def route(query: str) -> QueryKind:
    label = await llm.classify(
        query,
        labels=[k.value for k in QueryKind],
    )
    return QueryKind(label)


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    kind = await route(question)

    if kind == QueryKind.POLICY:
        ctx = await acl_retriever.search(question, k=8)
    elif kind == QueryKind.TROUBLESHOOT:
        ctx = await hybrid_retriever.search(question, k=10)
    else:
        ctx = await retriever.search(question, k=6)

    return await agent.run(format_prompt(question, ctx))
