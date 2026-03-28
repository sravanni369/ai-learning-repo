"""
RAG Technique #21 — Dartboard Retrieval
Category: Advanced Retrieval | Type: Diversified retrieval / Coverage-first
Key Feature: MMR-based diversified retrieval to reduce redundancy
"""

import numpy as np


def cosine_sim(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def mmr_select(
    candidates: list[dict],
    k: int,
    lambda_param: float = 0.5,
) -> list[dict]:
    """
    Maximal Marginal Relevance selection.
    Each candidate must have an 'embedding' key (list[float]).
    lambda_param: 1.0 = pure relevance, 0.0 = pure diversity.
    """
    if not candidates:
        return []

    selected: list[dict] = []
    remaining = list(candidates)

    # Pick highest-relevance first (assumes candidates already sorted by relevance)
    selected.append(remaining.pop(0))

    while remaining and len(selected) < k:
        best_score = -float("inf")
        best_idx = 0

        for i, cand in enumerate(remaining):
            relevance = cand.get("score", 1.0)
            max_sim = max(
                cosine_sim(cand["embedding"], s["embedding"]) for s in selected
            )
            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = i

        selected.append(remaining.pop(best_idx))

    return selected


async def run(question: str) -> str:
    candidates = await retriever.search_with_embeddings(question, k=50)
    ctx = mmr_select(candidates, k=10)
    return await llm.generate(answer_prompt(question, ctx))
