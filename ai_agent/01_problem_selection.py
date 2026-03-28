"""
Building AI Agents — Step 1: Problem Selection
Day 29 / Agentic AI Series

Guidelines for choosing the right problem for your first agent.
"""

from dataclasses import dataclass


@dataclass
class AgentProblem:
    name: str
    description: str
    inputs: list[str]
    outputs: list[str]
    max_steps: int
    tools_needed: list[str]
    is_low_stakes: bool

    def is_good_first_agent(self) -> tuple[bool, list[str]]:
        """Validate whether this problem fits a first-agent profile."""
        issues = []
        if self.max_steps > 5:
            issues.append(f"Too many steps ({self.max_steps}); aim for ≤5.")
        if len(self.tools_needed) > 3:
            issues.append(f"Too many tools ({len(self.tools_needed)}); aim for ≤3.")
        if not self.is_low_stakes:
            issues.append("High-stakes problems should not be a first agent.")
        return len(issues) == 0, issues


# — Example problems ————————————————————————————————
GOOD_EXAMPLES = [
    AgentProblem(
        name="Research Brief",
        description="Given a company name, produce a 5-point competitive summary.",
        inputs=["company_name"],
        outputs=["5-point summary"],
        max_steps=3,
        tools_needed=["web_search", "summariser"],
        is_low_stakes=True,
    ),
    AgentProblem(
        name="Meeting Prep",
        description="Given a calendar event, find background on each attendee.",
        inputs=["calendar_event"],
        outputs=["attendee_profiles"],
        max_steps=4,
        tools_needed=["calendar_api", "web_search"],
        is_low_stakes=True,
    ),
    AgentProblem(
        name="Content Draft",
        description="Given a topic + outline, produce a first draft for human review.",
        inputs=["topic", "outline"],
        outputs=["draft"],
        max_steps=2,
        tools_needed=["llm_writer"],
        is_low_stakes=True,
    ),
]

BAD_EXAMPLES = [
    AgentProblem(
        name="Autonomous Trading",
        description="Monitor markets and execute trades automatically.",
        inputs=["portfolio", "market_feed"],
        outputs=["trade_orders"],
        max_steps=15,
        tools_needed=["market_api", "broker_api", "risk_model", "news_scraper"],
        is_low_stakes=False,
    ),
]


if __name__ == "__main__":
    for problem in GOOD_EXAMPLES + BAD_EXAMPLES:
        ok, issues = problem.is_good_first_agent()
        status = "✅ Good first agent" if ok else "❌ Avoid for first agent"
        print(f"\n{status}: {problem.name}")
        for issue in issues:
            print(f"  • {issue}")
