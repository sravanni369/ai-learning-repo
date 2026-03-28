"""
Building AI Agents — Step 3: Five-Step Agent Builder
Day 29 / Agentic AI Series

A structured scaffold that walks through all five steps to a running agent.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Callable, Awaitable


# — Data models ————————————————————————————————————————
@dataclass
class AgentSpec:
    """Step 1 — Precise goal statement."""
    goal: str                       # One sentence, specific + measurable
    tools: list[str] = field(default_factory=list)   # Step 2 — max 3
    system_prompt: str = ""         # Step 3

    def validate(self) -> list[str]:
        issues = []
        if len(self.goal.split()) < 5:
            issues.append("Goal too vague — add measurable outcome.")
        if len(self.tools) > 3:
            issues.append(f"Too many tools ({len(self.tools)}). Keep ≤3 for first agent.")
        if not self.system_prompt:
            issues.append("System prompt missing — define role, format, constraints.")
        return issues


@dataclass
class TestResult:
    input: str
    output: str
    passed: bool
    notes: str = ""


# — Step 3: System prompt builder ——————————————————————————————
def build_system_prompt(role: str, output_format: str, constraints: list[str]) -> str:
    """Compose a system prompt from role, format, and constraint components."""
    constraint_block = "\n".join(f"- {c}" for c in constraints)
    return (
        f"You are {role}.\n\n"
        f"Output format:\n{output_format}\n\n"
        f"Constraints:\n{constraint_block}"
    )


# — Step 4: Test harness ——————————————————————————————————
async def test_agent(
    agent_fn: Callable[[str], Awaitable[str]],
    examples: list[str],
    evaluator: Callable[[str, str], bool] | None = None,
) -> list[TestResult]:
    """
    Run the agent on N real examples and collect results.
    Aim for at least 10 examples before deploying.
    """
    results = []
    for inp in examples:
        output = await agent_fn(inp)
        passed = evaluator(inp, output) if evaluator else True
        results.append(TestResult(input=inp, output=output, passed=passed))

    pass_rate = sum(r.passed for r in results) / len(results) * 100
    print(f"\nTest pass rate: {pass_rate:.1f}% ({len(results)} examples)")
    return results


# — Step 5: Human review queue ————————————————————————————————
@dataclass
class ReviewItem:
    input: str
    output: str
    reviewed: bool = False
    approved: bool = False
    reviewer_notes: str = ""


class HumanReviewQueue:
    """
    Route every agent output through a human reviewer for the first two weeks.
    Track modification rate and use it as a signal to graduate the agent.
    """
    def __init__(self):
        self._queue: list[ReviewItem] = []

    def enqueue(self, inp: str, output: str) -> int:
        item = ReviewItem(input=inp, output=output)
        self._queue.append(item)
        return len(self._queue) - 1

    def review(self, idx: int, approved: bool, notes: str = "") -> None:
        item = self._queue[idx]
        item.reviewed = True
        item.approved = approved
        item.reviewer_notes = notes

    @property
    def modification_rate(self) -> float:
        reviewed = [r for r in self._queue if r.reviewed]
        if not reviewed:
            return 0.0
        rejected = sum(1 for r in reviewed if not r.approved)
        return rejected / len(reviewed)

    @property
    def completion_rate(self) -> float:
        if not self._queue:
            return 0.0
        return sum(1 for r in self._queue if r.reviewed and r.approved) / len(self._queue)

    def ready_to_graduate(self) -> bool:
        """Agent earns autonomy when completion > 90% and modification < 10%."""
        return self.completion_rate > 0.90 and self.modification_rate < 0.10


# — Example usage ——————————————————————————————————————
async def example_research_agent(company_name: str) -> str:
    """
    Minimal research agent stub.
    Replace with your real LLM + tool calls.
    """
    return f"[STUB] Competitive summary for {company_name}: ..."


async def main():
    spec = AgentSpec(
        goal="Given a company name, find 3 recent news items and summarise each in 2 sentences.",
        tools=["web_search", "summariser"],
        system_prompt=build_system_prompt(
            role="a concise competitive intelligence analyst",
            output_format="3 bullet points, each ≤2 sentences, with source URL",
            constraints=[
                "Never fabricate facts",
                "Always include the publication date",
                "Flag if no recent news is found",
            ],
        ),
    )

    issues = spec.validate()
    if issues:
        print("Spec issues:\n" + "\n".join(f"  • {i}" for i in issues))
        return

    print("Spec valid ✅")
    print(f"\nSystem prompt:\n{spec.system_prompt}")

    test_inputs = ["Anthropic", "OpenAI", "Mistral AI", "Cohere", "Together AI"]
    await test_agent(example_research_agent, test_inputs)

    queue = HumanReviewQueue()
    idx = queue.enqueue("Anthropic", "[STUB] summary...")
    queue.review(idx, approved=True, notes="Looks good")
    print(f"\nModification rate : {queue.modification_rate:.0%}")
    print(f"Ready to graduate : {queue.ready_to_graduate()}")


if __name__ == "__main__":
    asyncio.run(main())
