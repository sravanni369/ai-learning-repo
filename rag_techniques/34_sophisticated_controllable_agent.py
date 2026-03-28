"""
RAG Technique #34 — Sophisticated Controllable Agent
Category: Special Technique | Type: Deterministic agentic RAG
Key Feature: Deterministic control graph + per-step verification + re-planning
"""

from pydantic_ai import Agent
from dataclasses import dataclass, field


@dataclass
class Task:
    task: str
    query: str


@dataclass
class State:
    question: str
    tasks: list[Task] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Use a deterministic control graph + verification.",
)


async def plan(question: str) -> list[Task]:
    """Decompose the question into ordered sub-tasks with explicit retrieval queries."""
    raw = await llm.generate_json(
        f"Decompose into steps. Each step: {{task, query}}.\nQuestion: {question}"
    )
    return [Task(**t) for t in raw]


def summarize(evidence: list[dict]) -> str:
    return "\n".join(e.get("content", "")[:300] for e in evidence)


async def verify(answer: str, evidence: list[dict]) -> bool:
    return await llm.yes_no(
        f"Is the answer supported by evidence?\nA: {answer}\nE: {summarize(evidence)}"
    )


def format_prompt(task: str, evidence: list[dict]) -> str:
    ctx_text = "\n\n".join(e.get("content", "") for e in evidence)
    return f"Evidence:\n{ctx_text}\n\nTask: {task}"


def final_synthesis_prompt(question: str, answers: list[str]) -> str:
    joined = "\n\n".join(f"Step {i+1}: {a}" for i, a in enumerate(answers))
    return f"Synthesize these step answers into a final response.\n\n{joined}\n\nOriginal question: {question}"


async def run(question: str) -> str:
    s = State(question=question)
    s.tasks = await plan(question)

    for t in s.tasks:
        evidence = await retriever.search(t.query, k=10)
        draft = await agent.run(format_prompt(t.task, evidence))

        if not await verify(draft, evidence):
            rewritten = await llm.rewrite(t.query)
            refined_evidence = await retriever.search(rewritten, k=15)
            draft = await agent.run(format_prompt(t.task, refined_evidence))

        s.answers.append(draft)

    return await llm.generate(final_synthesis_prompt(question, s.answers))
