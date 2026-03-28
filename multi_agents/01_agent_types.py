"""
Multi-Agent Systems — Chapter 5: Orchestration & Agent Types
Source: Building Applications with AI Agents (Michael Albada, O'Reilly 2025)

Covers: Reflex, ReAct, Planner-Executor, Query-Decomposition,
        Reflection, and Deep Research agent patterns.
"""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# —— Base agent interface ——————————————————————————————
@dataclass
class AgentInput:
    query: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentOutput:
    answer: str
    steps: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)


class BaseAgent(ABC):
    def __init__(self, name: str, llm, tools: list):
        self.name = name
        self.llm = llm
        self.tools = {t.__name__: t for t in tools}

    @abstractmethod
    async def run(self, inp: AgentInput) -> AgentOutput:
        ...


# —— 1. Reflex Agent ———————————————————————————————————
# Condition → action mapping; no planning or memory.

class ReflexAgent(BaseAgent):
    """
    Stateless condition-action agent.
    Best for: rule-based routing, simple classification, alert handling.
    """

    def __init__(self, name: str, llm, tools: list, rules: dict[str, str]):
        super().__init__(name, llm, tools)
        # rules: {keyword_in_query → tool_name}
        self.rules = rules

    async def run(self, inp: AgentInput) -> AgentOutput:
        for keyword, tool_name in self.rules.items():
            if keyword.lower() in inp.query.lower():
                tool = self.tools.get(tool_name)
                if tool:
                    result = await tool(inp.query)
                    return AgentOutput(answer=str(result), steps=[f"Matched rule: {keyword} → {tool_name}"])
        # Default: pass to LLM
        answer = await self.llm.generate(inp.query)
        return AgentOutput(answer=answer, steps=["No rule matched; used LLM directly"])


# —— 2. ReAct Agent ————————————————————————————————————
# Reason → Act → Observe loop (Yao et al., 2022)

class ReActAgent(BaseAgent):
    """
    Interleaves chain-of-thought reasoning with tool execution.
    Best for: multi-step Q&A, research, troubleshooting.
    """

    async def run(self, inp: AgentInput, max_steps: int = 6) -> AgentOutput:
        scratchpad: list[str] = []
        observation = ""

        for step in range(max_steps):
            # Reason
            thought_prompt = (
                f"Question: {inp.query}\n"
                f"Scratchpad:\n{''.join(scratchpad)}\n"
                f"Observation: {observation}\n"
                "Thought: What should I do next? "
                "Reply with: Thought: <reasoning> | Action: <tool_name>(<args>) "
                "| or FINISH: <answer>"
            )
            raw = await self.llm.generate(thought_prompt)
            scratchpad.append(f"Step {step+1}: {raw}\n")

            if raw.startswith("FINISH:"):
                return AgentOutput(answer=raw[7:].strip(), steps=scratchpad)

            # Act
            action_part = raw.split("Action:")[-1].strip() if "Action:" in raw else ""
            if action_part:
                tool_name = action_part.split("(")[0].strip()
                args = action_part.split("(")[1].rstrip(")") if "(" in action_part else ""
                tool = self.tools.get(tool_name)
                observation = str(await tool(args)) if tool else f"Unknown tool: {tool_name}"
            else:
                observation = "No action taken."

        # Exhausted steps
        final = await self.llm.generate(f"Summarise findings for: {inp.query}\n{''.join(scratchpad)}")
        return AgentOutput(answer=final, steps=scratchpad)


# —— 3. Planner-Executor Agent ——————————————————————————
@dataclass
class Plan:
    steps: list[str]
    tool_per_step: list[str | None]


class PlannerExecutorAgent(BaseAgent):
    """
    Plan the full task upfront, then execute each step sequentially.
    Best for: structured workflows with known sub-tasks.
    """

    async def _plan(self, query: str) -> Plan:
        raw = await self.llm.generate_json(
            f"Break this task into ordered steps with an optional tool per step.\n"
            f"Task: {query}\n"
            f"Available tools: {list(self.tools.keys())}\n"
            f"Return JSON: {{steps: [str], tool_per_step: [str|null]}}"
        )
        return Plan(**raw)

    async def run(self, inp: AgentInput) -> AgentOutput:
        plan = await self._plan(inp.query)
        results: list[str] = []

        for step, tool_name in zip(plan.steps, plan.tool_per_step):
            if tool_name and tool_name in self.tools:
                result = await self.tools[tool_name](step)
            else:
                result = await self.llm.generate(step)
            results.append(f"{step}: {result}")

        final = await self.llm.generate(
            f"Synthesise these step results into a final answer for: {inp.query}\n"
            + "\n".join(results)
        )
        return AgentOutput(answer=final, steps=results)


# —— 4. Query-Decomposition Agent ——————————————————————
class QueryDecompositionAgent(BaseAgent):
    """
    Decompose a complex query into parallel sub-queries, run them concurrently.
    Best for: multi-faceted questions, research synthesis.
    """

    async def _decompose(self, query: str) -> list[str]:
        return await self.llm.generate_list(
            f"Decompose into independent sub-questions:\n{query}"
        )

    async def run(self, inp: AgentInput) -> AgentOutput:
        sub_queries = await self._decompose(inp.query)

        # Execute all sub-queries in parallel
        sub_answers = await asyncio.gather(
            *[self.llm.generate(q) for q in sub_queries]
        )

        combined = "\n".join(f"Q: {q}\nA: {a}" for q, a in zip(sub_queries, sub_answers))
        final = await self.llm.generate(
            f"Synthesise these sub-answers into a complete response for: {inp.query}\n\n{combined}"
        )
        return AgentOutput(answer=final, steps=list(sub_queries))


# —— 5. Reflection Agent ——————————————————————————————
class ReflectionAgent(BaseAgent):
    """
    Generate a draft, critique it, then refine — iteratively.
    Best for: high-quality content generation, code review, report writing.
    """

    async def _critique(self, query: str, draft: str) -> str:
        return await self.llm.generate(
            f"Critique this draft for the task: {query}\n\nDraft:\n{draft}\n\n"
            "List specific weaknesses and improvements needed."
        )

    async def _refine(self, query: str, draft: str, critique: str) -> str:
        return await self.llm.generate(
            f"Revise the draft based on the critique.\n\nTask: {query}\n"
            f"Draft:\n{draft}\n\nCritique:\n{critique}\n\nRevised draft:"
        )

    async def run(self, inp: AgentInput, iterations: int = 2) -> AgentOutput:
        draft = await self.llm.generate(inp.query)
        steps = [f"Initial draft: {draft[:100]}..."]

        for i in range(iterations):
            critique = await self._critique(inp.query, draft)
            draft = await self._refine(inp.query, draft, critique)
            steps.append(f"Iteration {i+1} critique applied.")

        return AgentOutput(answer=draft, steps=steps)


# —— 6. Deep Research Agent ———————————————————————————
class DeepResearchAgent(BaseAgent):
    """
    Multi-round web search + synthesis for open-ended research tasks.
    Best for: literature reviews, competitive analysis, fact-finding.
    """

    async def run(self, inp: AgentInput, rounds: int = 3) -> AgentOutput:
        findings: list[str] = []
        query = inp.query

        for r in range(rounds):
            # Search
            search_tool = self.tools.get("web_search")
            if search_tool:
                results = await search_tool(query)
                findings.extend(results if isinstance(results, list) else [str(results)])

            # Decide follow-up
            follow_up = await self.llm.generate_optional(
                f"Given these findings, what follow-up search would improve the research?\n"
                f"Original question: {inp.query}\n"
                f"Findings so far: {findings}\n"
                "Reply with a search query or DONE."
            )
            if not follow_up or follow_up.strip().upper() == "DONE":
                break
            query = follow_up
            steps_log = [f"Round {r+1}: searched '{query}'"]

        synthesis = await self.llm.generate(
            f"Write a comprehensive research summary for: {inp.query}\n\n"
            f"Evidence gathered:\n" + "\n".join(findings)
        )
        return AgentOutput(answer=synthesis, steps=findings)
