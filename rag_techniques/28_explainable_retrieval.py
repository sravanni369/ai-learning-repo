"""
RAG Technique #28 — Explainable Retrieval
Category: Explainability | Type: Attribution / Transparency
Key Feature: Show why each hit was retrieved + which evidence supports the answer
"""

from dataclasses import dataclass


@dataclass
class Hit:
    id: str
    content: str
    score: float
    matched_terms: list[str]
    metadata: dict


@dataclass
class ExplainableResult:
    answer: str
    evidence: list[Hit]
    why: list[dict]   # one explanation dict per hit


def explain_scores(question: str, hits: list[Hit]) -> list[dict]:
    """
    Build a human-readable explanation for each retrieval hit.
    In production, wire in actual BM25 term matches + vector similarity scores.
    """
    explanations = []
    for h in hits:
        explanations.append({
            "chunk_id": h.id,
            "vector_score": round(h.score, 4),
            "matched_terms": h.matched_terms,
            "metadata": h.metadata,
            "preview": h.content[:120] + "…",
        })
    return explanations


def answer_with_citations_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(
        f"[{i+1}] {h.content}" for i, h in enumerate(hits)
    )
    return (
        f"Answer the question using the numbered sources below. "
        f"Cite source numbers inline, e.g. [1].\n\n"
        f"{ctx}\n\nQuestion: {question}"
    )


async def run(question: str) -> ExplainableResult:
    hits: list[Hit] = await retriever.search_with_scores(question, k=8)
    why = explain_scores(question, hits)
    answer = await llm.generate(answer_with_citations_prompt(question, hits))
    return ExplainableResult(answer=answer, evidence=hits, why=why)
