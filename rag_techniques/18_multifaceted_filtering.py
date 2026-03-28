"""
RAG Technique #18 — Multi-faceted Filtering
Category: Advanced Retrieval | Type: Metadata & rule-based filtering
Key Feature: Metadata-aware retrieval (ACL / tenant / product)
"""

from pydantic_ai import Agent
from dataclasses import dataclass


@dataclass
class User:
    tenant: str
    role: str
    product: str


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Respect metadata filters (ACL, tenant, product).",
)


@agent.tool
async def search(query: str, k: int, where: dict) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, k, where=where)


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str, user: User) -> str:
    where = {"tenant": user.tenant, "role": user.role, "product": user.product}
    ctx = await search(question, k=8, where=where)
    return await agent.run(format_prompt(question, ctx))
