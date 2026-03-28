"""
Building AI Agents — Step 4: Common Mistakes & Fixes
Day 29 / Agentic AI Series

Patterns to detect and fix the five most common first-agent mistakes.
"""

import logging
import time
from dataclasses import dataclass, field
from functools import wraps
from typing import Callable, Awaitable, Any

logger = logging.getLogger(__name__)


# — Mistake 1: Problem too complex ————————————————————————————
def validate_complexity(
    step_count: int,
    tool_count: int,
    is_reversible: bool,
) -> list[str]:
    """Return a list of complexity warnings."""
    warnings = []
    if step_count > 5:
        warnings.append(f"Too many steps ({step_count}). Start with ≤5.")
    if tool_count > 3:
        warnings.append(f"Too many tools ({tool_count}). Use ≤3 for your first agent.")
    if not is_reversible:
        warnings.append("Irreversible actions are high-risk. Add a human approval step.")
    return warnings


# — Mistake 2: Vague system prompt ————————————————————————————
@dataclass
class SystemPromptChecker:
    prompt: str

    def missing_sections(self) -> list[str]:
        missing = []
        keywords = {
            "role": ["you are", "your role", "act as"],
            "format": ["format", "output", "respond with", "return"],
            "constraints": ["never", "always", "must", "do not", "avoid"],
        }
        lower = self.prompt.lower()
        for section, hints in keywords.items():
            if not any(h in lower for h in hints):
                missing.append(section)
        return missing

    def is_specific_enough(self) -> bool:
        return len(self.prompt.split()) >= 30 and not self.missing_sections()


# — Mistake 3: Not testing edge cases —————————————————————————
EDGE_CASES = {
    "missing_data": "",
    "ambiguous_input": "Tell me about it",
    "very_long_input": "word " * 2000,
    "unusual_format": "{'key': [1, None, True, 'mixed']}",
    "empty_query": "   ",
}


async def run_edge_case_tests(
    agent_fn: Callable[[str], Awaitable[str]],
) -> dict[str, str | Exception]:
    results: dict[str, str | Exception] = {}
    for name, inp in EDGE_CASES.items():
        try:
            results[name] = await agent_fn(inp)
        except Exception as e:
            results[name] = e
            logger.warning("Edge case '%s' raised: %s", name, e)
    return results


# — Mistake 4: No monitoring ——————————————————————————————————
@dataclass
class RunRecord:
    run_id: str
    input: str
    output: str | None
    error: str | None
    latency_ms: float
    timestamp: float = field(default_factory=time.time)


class AgentMonitor:
    def __init__(self):
        self._runs: list[RunRecord] = []
        self._error_threshold = 0.10   # alert if error rate > 10%

    def log(self, record: RunRecord) -> None:
        self._runs.append(record)
        if record.error:
            logger.error("Agent run %s failed: %s", record.run_id, record.error)
        self._check_error_rate()

    def _check_error_rate(self) -> None:
        if len(self._runs) < 10:
            return
        recent = self._runs[-50:]
        rate = sum(1 for r in recent if r.error) / len(recent)
        if rate > self._error_threshold:
            logger.critical("⚠️  Error rate %.0f%% — investigate immediately.", rate * 100)

    def weekly_summary(self) -> dict:
        if not self._runs:
            return {}
        errors = [r for r in self._runs if r.error]
        return {
            "total_runs": len(self._runs),
            "error_count": len(errors),
            "error_rate": len(errors) / len(self._runs),
            "avg_latency_ms": sum(r.latency_ms for r in self._runs) / len(self._runs),
        }


def monitored(monitor: AgentMonitor):
    """Decorator that wraps an async agent function with automatic monitoring."""
    import uuid

    def decorator(fn: Callable[..., Awaitable[Any]]):
        @wraps(fn)
        async def wrapper(*args, **kwargs):
            run_id = str(uuid.uuid4())[:8]
            start = time.perf_counter()
            error = None
            output = None
            try:
                output = await fn(*args, **kwargs)
            except Exception as e:
                error = str(e)
                raise
            finally:
                latency = (time.perf_counter() - start) * 1000
                monitor.log(RunRecord(
                    run_id=run_id,
                    input=str(args[0]) if args else "",
                    output=output,
                    error=error,
                    latency_ms=latency,
                ))
            return output
        return wrapper
    return decorator


# — Quick demo ————————————————————————————————————————————
if __name__ == "__main__":
    import asyncio

    monitor = AgentMonitor()

    @monitored(monitor)
    async def my_agent(question: str) -> str:
        if not question.strip():
            raise ValueError("Empty input")
        return f"Answer to: {question}"

    async def main():
        # Complexity check
        warnings = validate_complexity(step_count=3, tool_count=2, is_reversible=True)
        print("Complexity warnings:", warnings or "None ✅")

        # Prompt check
        checker = SystemPromptChecker(
            "You are a research assistant. Return a 3-bullet summary. "
            "Never fabricate facts and always cite sources."
        )
        print("Missing sections:", checker.missing_sections() or "None ✅")

        # Monitored runs
        for q in ["What is RAG?", "", "Explain LangChain"]:
            try:
                await my_agent(q)
            except Exception:
                pass

        print("\nWeekly summary:", monitor.weekly_summary())

    asyncio.run(main())
