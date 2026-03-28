"""
RAG Technique #19 — Hierarchical Indices
Category: Advanced Retrieval | Type: Hierarchical retrieval (coarse→fine)
Key Feature: Coarse→fine retrieval across doc/section/chunk indices
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Coarse-to-fine retrieval over hierarchical indices.",
)


@agent.tool
async def doc_search(query: str, k: int = 5) -> list[dict]:
    return await doc_index.search(query, k=k)


@agent.tool
async def section_search(query: str, doc_ids: list[str], k: int = 10) -> list[dict]:
    return await section_index.search(query, doc_ids=doc_ids, k=k)


@agent.tool
async def chunk_search(query: str, section_ids: list[str], k: int = 12) -> list[dict]:
    return await chunk_index.search(query, section_ids=section_ids, k=k)


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    docs = await doc_search(question, k=5)
    secs = await section_search(question, [d["id"] for d in docs], k=10)
    chunks = await chunk_search(question, [s["id"] for s in secs], k=12)
    return await agent.run(format_prompt(question, chunks[:6]))
