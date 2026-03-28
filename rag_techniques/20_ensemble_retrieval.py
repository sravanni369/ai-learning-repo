"""
RAG Technique #20 — Ensemble Retrieval
Category: Advanced Retrieval | Type: Retriever ensembling
Key Feature: Merge results from dense / sparse / domain retrievers
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Ensemble multiple retrievers and merge results.",
)


@agent.tool
async def dense_search(query: str, k: int = 10) -> list[dict]:
    return await dense_retriever.search(query, k=k)


@agent.tool
async def sparse_search(query: str, k: int = 10) -> list[dict]:
    return await bm25.search(query, k=k)


@agent.tool
async def domain_search(query: str, k: int = 10) -> list[dict]:
    return await domain_retriever.search(query, k=k)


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


async def run(question: str) -> str:
    hits = []
    for tool in (dense_search, sparse_search, domain_search):
        hits.extend(await tool(question, k=10))

    ctx = deduplicate(hits)[:8]
    return await agent.run(format_prompt(question, ctx))
