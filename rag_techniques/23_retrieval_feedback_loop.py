"""
RAG Technique #23 — Retrieval with Feedback Loop
Category: Iterative Techniques | Type: Online learning / Feedback
Key Feature: Log interactions and use feedback to improve reranking over time
"""

from pydantic_ai import Agent
from dataclasses import dataclass, field
from datetime import datetime
import uuid


@dataclass
class Interaction:
    id: str
    question: str
    context: list[dict]
    answer: str
    user_id: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    feedback: str | None = None   # "good" | "bad" | None


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Log feedback to improve retrieval over time.",
)

# In-memory store (replace with a real DB)
_interactions: dict[str, Interaction] = {}


@agent.tool
async def retrieve(query: str, k: int = 6) -> list[dict]:
    return await retriever.search(query, k=k)


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str, user_id: str) -> dict:
    ctx = await retrieve(question, k=6)
    answer = await agent.run(format_prompt(question, ctx))
    interaction_id = str(uuid.uuid4())

    _interactions[interaction_id] = Interaction(
        id=interaction_id,
        question=question,
        context=ctx,
        answer=answer,
        user_id=user_id,
    )
    return {"answer": answer, "interaction_id": interaction_id}


async def on_feedback(interaction_id: str, label: str):
    """Call this endpoint when the user rates the response."""
    if interaction_id in _interactions:
        _interactions[interaction_id].feedback = label

    # Persist label and trigger optional reranker fine-tuning
    await logs.store_feedback(interaction_id, label)
    await trainer.maybe_update_reranker()
