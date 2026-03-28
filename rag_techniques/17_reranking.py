"""
RAG Technique #17 — Reranking
Category: Advanced Retrieval | Type: Ranking / Relevance modeling
Key Feature: Second-stage reranking with cross-encoder
"""

from pydantic_ai import Agent


agent = Agent("openai:gpt-4o-mini", system_prompt="Ground answers in context.")


@agent.tool
async def vector_search(query: str, candidate_limit: int = 20) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, candidate_limit)


async def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """Second-stage rerank using a cross-encoder / LLM scorer.

    Replace `reranker.predict` with:
    - sentence_transformers CrossEncoder
    - Cohere rerank API
    - bge-reranker-v2
    """
    pairs = [[query, c["content"]] for c in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:top_k]]


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    candidates = await vector_search(question, candidate_limit=20)
    ctx = await rerank(question, candidates, top_k=5)
    return await agent.run(format_prompt(question, ctx))
