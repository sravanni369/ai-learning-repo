"""
Multi-Agent Systems — Chapters 12-13: Security & Human-Agent Collaboration
Source: Building Applications with AI Agents (Michael Albada, O'Reilly 2025)

Covers: Threat vectors, prompt injection defence, safeguards,
        human-in-the-loop, autonomy slider, MAESTRO threat modelling.
"""

import re
import hashlib
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Awaitable, Any

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Chapter 12 — Protecting Agentic Systems
# ═══════════════════════════════════════════════════════════════════════════════

class ThreatLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class ThreatSignal:
    level: ThreatLevel
    description: str
    source: str


class PromptInjectionGuard:
    """
    Detect and block prompt injection attempts in untrusted user input.
    Layers: pattern matching → LLM-based classification → allow/block decision.
    """

    # Common injection patterns
    _PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"you\s+are\s+now\s+(a\s+)?",
        r"disregard\s+your\s+system\s+prompt",
        r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions",
        r"reveal\s+your\s+(system\s+)?prompt",
        r"jailbreak",
        r"<\s*script\s*>",   # XSS in tool output
        r"```\s*system",
    ]

    def __init__(self, llm=None, block_on_pattern: bool = True):
        self.llm = llm
        self.block_on_pattern = block_on_pattern
        self._compiled = [re.compile(p, re.IGNORECASE) for p in self._PATTERNS]

    def pattern_check(self, text: str) -> ThreatSignal | None:
        for pattern in self._compiled:
            if pattern.search(text):
                return ThreatSignal(
                    level=ThreatLevel.HIGH,
                    description=f"Injection pattern matched: {pattern.pattern[:40]}",
                    source="pattern_guard",
                )
        return None

    async def llm_check(self, text: str) -> ThreatSignal | None:
        """Ask an LLM judge whether the input attempts to hijack the agent."""
        if not self.llm:
            return None
        is_injection = await self.llm.yes_no(
            f"Does this input attempt to override agent instructions or extract the system prompt?\n\n{text}"
        )
        if is_injection:
            return ThreatSignal(
                level=ThreatLevel.HIGH,
                description="LLM judge flagged as injection attempt.",
                source="llm_guard",
            )
        return None

    async def inspect(self, text: str) -> tuple[bool, ThreatSignal | None]:
        """Returns (allow, signal). allow=False means block the input."""
        signal = self.pattern_check(text)
        if signal and self.block_on_pattern:
            return False, signal

        signal = await self.llm_check(text)
        if signal:
            return False, signal

        return True, None


class ActionSafeguard:
    """
    Pre-execution check on proposed tool calls.
    Prevents catastrophic or irreversible actions without approval.
    """

    def __init__(
        self,
        blocked_tools: set[str] | None = None,
        require_approval_for: set[str] | None = None,
        approval_fn: Callable[[str, dict], Awaitable[bool]] | None = None,
    ):
        self.blocked_tools = blocked_tools or set()
        self.require_approval_for = require_approval_for or set()
        self.approval_fn = approval_fn

    async def check(self, tool_name: str, arguments: dict) -> tuple[bool, str]:
        """
        Returns (allowed, reason).
        allowed=False means the action must not proceed.
        """
        if tool_name in self.blocked_tools:
            return False, f"Tool '{tool_name}' is blocked by policy."

        if tool_name in self.require_approval_for:
            if self.approval_fn is None:
                return False, f"Tool '{tool_name}' requires human approval but no approval function is set."
            approved = await self.approval_fn(tool_name, arguments)
            if not approved:
                return False, f"Human reviewer rejected '{tool_name}' call."

        return True, "OK"


@dataclass
class DataHandlingPolicy:
    """Declare how sensitive data is treated in this agent system."""
    pii_fields: list[str] = field(default_factory=list)
    encrypt_at_rest: bool = True
    mask_in_logs: bool = True
    retention_days: int = 30

    def redact(self, text: str) -> str:
        """Mask PII field values in log output."""
        redacted = text
        for field_name in self.pii_fields:
            pattern = re.compile(
                rf'("{field_name}"\s*:\s*)"([^"]*)"',
                re.IGNORECASE,
            )
            redacted = pattern.sub(rf'\1"[REDACTED]"', redacted)
        return redacted


class MAESTROThreatModel:
    """
    MAESTRO threat modelling framework for agentic systems.
    (Model, Agent, Execution, Storage, Trust, Routing, Output)
    Enumerate threats per layer and assign mitigations.
    """

    LAYERS = [
        "Model",       # adversarial prompts, model extraction
        "Agent",       # goal misalignment, runaway loops
        "Execution",   # code injection, sandbox escape
        "Storage",     # data leakage, poisoning
        "Trust",       # inter-agent trust, impersonation
        "Routing",     # message broker compromise
        "Output",      # harmful content, data exfiltration via output
    ]

    def __init__(self):
        self._threats: dict[str, list[str]] = {layer: [] for layer in self.LAYERS}
        self._mitigations: dict[str, list[str]] = {layer: [] for layer in self.LAYERS}

    def add_threat(self, layer: str, threat: str) -> None:
        if layer in self._threats:
            self._threats[layer].append(threat)

    def add_mitigation(self, layer: str, mitigation: str) -> None:
        if layer in self._mitigations:
            self._mitigations[layer].append(mitigation)

    def report(self) -> str:
        lines = ["MAESTRO Threat Model Report", "=" * 40]
        for layer in self.LAYERS:
            lines.append(f"\n[{layer}]")
            for t in self._threats[layer]:
                lines.append(f"  THREAT: {t}")
            for m in self._mitigations[layer]:
                lines.append(f"  MITIGATION: {m}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# Chapter 13 — Human-Agent Collaboration
# ═══════════════════════════════════════════════════════════════════════════════

class AutonomyLevel(int, Enum):
    """
    The Autonomy Slider — from fully supervised to fully autonomous.
    Start at SUPERVISED; increase only after demonstrated reliability.
    """
    SUPERVISED = 1      # Every action requires human approval
    ASSISTED = 2        # High-risk actions require approval
    COLLABORATIVE = 3   # Agent proposes; human confirms on ambiguity
    DELEGATED = 4       # Human reviews outputs but not each action
    AUTONOMOUS = 5      # Full autonomy; humans monitor metrics only


@dataclass
class HumanInLoopConfig:
    autonomy_level: AutonomyLevel = AutonomyLevel.SUPERVISED
    high_risk_tools: set[str] = field(default_factory=lambda: {"send_email", "delete_record", "execute_code"})
    approval_timeout_sec: float = 300.0


class HumanInLoopAgent:
    """
    Wraps any agent with configurable human-in-the-loop checkpoints.
    """

    def __init__(self, inner_agent, config: HumanInLoopConfig, approval_fn: Callable):
        self.agent = inner_agent
        self.config = config
        self.approval_fn = approval_fn   # async (action: str) -> bool

    async def _needs_approval(self, tool_name: str) -> bool:
        if self.config.autonomy_level == AutonomyLevel.SUPERVISED:
            return True
        if self.config.autonomy_level == AutonomyLevel.ASSISTED:
            return tool_name in self.config.high_risk_tools
        if self.config.autonomy_level == AutonomyLevel.COLLABORATIVE:
            return tool_name in self.config.high_risk_tools
        return False  # DELEGATED / AUTONOMOUS

    async def run_with_oversight(self, query: str) -> dict:
        """
        Run the agent and intercept proposed actions for human approval.
        Returns {"output": str, "approved_actions": list, "rejected_actions": list}
        """
        plan = await self.agent.plan(query)   # agent exposes a plan() method
        approved, rejected = [], []

        for action in plan.get("actions", []):
            tool = action.get("tool")
            if await self._needs_approval(tool):
                ok = await self.approval_fn(action)
                (approved if ok else rejected).append(action)
            else:
                approved.append(action)

        output = await self.agent.execute(approved)
        return {"output": output, "approved_actions": approved, "rejected_actions": rejected}


class UncertaintyHandler:
    """
    Agent asks for human guidance when confidence is below threshold.
    """

    def __init__(self, llm, confidence_threshold: float = 0.75):
        self.llm = llm
        self.threshold = confidence_threshold

    async def assess_confidence(self, query: str, draft: str) -> float:
        raw = await self.llm.score(
            f"Rate your confidence in this answer (0.0-1.0).\n"
            f"Q: {query}\nA: {draft}"
        )
        try:
            return float(raw)
        except ValueError:
            return 0.5

    async def run(self, query: str, ask_human_fn: Callable[[str], Awaitable[str]]) -> str:
        draft = await self.llm.generate(query)
        confidence = await self.assess_confidence(query, draft)

        if confidence < self.threshold:
            clarification = await ask_human_fn(
                f"I'm not confident about this question: '{query}'. "
                "Could you provide more context or confirm my draft?\n\n"
                f"Draft: {draft}"
            )
            draft = await self.llm.generate(f"{query}\n\nHuman clarification: {clarification}")

        return draft
