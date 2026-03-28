"""
Building AI Agents — Step 2: No-Code Tool Reference
Day 29 / Agentic AI Series

Reference guide and minimal Python wrappers for no-code agent platforms.
"""

from dataclasses import dataclass


@dataclass
class NoCodeTool:
    name: str
    best_for: str
    integrations: str
    free_tier: bool
    complexity: str   # low / medium / high
    url: str


NO_CODE_TOOLS = [
    NoCodeTool(
        name="Zapier with AI",
        best_for="Simple trigger-action workflows with 1-2 AI steps",
        integrations="6,000+ apps",
        free_tier=True,
        complexity="low",
        url="https://zapier.com",
    ),
    NoCodeTool(
        name="Make (formerly Integromat)",
        best_for="Automating existing workflows with AI steps added in",
        integrations="1,500+ apps",
        free_tier=True,
        complexity="medium",
        url="https://make.com",
    ),
    NoCodeTool(
        name="LangFlow",
        best_for="Complex agent workflows without full Python development",
        integrations="LangChain ecosystem",
        free_tier=True,
        complexity="medium",
        url="https://langflow.org",
    ),
    NoCodeTool(
        name="FlowiseAI",
        best_for="Visual LlamaIndex workflows with RAG support",
        integrations="LlamaIndex ecosystem",
        free_tier=True,
        complexity="medium",
        url="https://flowiseai.com",
    ),
    NoCodeTool(
        name="Claude.ai Projects",
        best_for="Knowledge agents over internal documents with zero setup",
        integrations="Claude native",
        free_tier=False,
        complexity="low",
        url="https://claude.ai",
    ),
]


def recommend_tool(
    step_count: int,
    needs_rag: bool,
    python_skill: str,   # "none" | "some" | "advanced"
) -> NoCodeTool:
    """Return the most appropriate tool for the given constraints."""
    if python_skill == "none" and step_count <= 2:
        return next(t for t in NO_CODE_TOOLS if t.name == "Zapier with AI")
    if needs_rag and python_skill in ("some", "advanced"):
        return next(t for t in NO_CODE_TOOLS if t.name == "LangFlow")
    if step_count > 5:
        return next(t for t in NO_CODE_TOOLS if t.name == "Make (formerly Integromat)")
    return next(t for t in NO_CODE_TOOLS if t.name == "Claude.ai Projects")


if __name__ == "__main__":
    print("— Available no-code agent tools —")
    for tool in NO_CODE_TOOLS:
        free = "Free tier ✅" if tool.free_tier else "Paid only"
        print(f"\n{tool.name} [{tool.complexity} complexity] — {free}")
        print(f"  Best for : {tool.best_for}")
        print(f"  URL      : {tool.url}")

    print("\n— Recommendation example —")
    pick = recommend_tool(step_count=3, needs_rag=True, python_skill="some")
    print(f"Recommended: {pick.name}")
