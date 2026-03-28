"""
Multi-Agent Systems — Chapters 9-11: Validation, Monitoring & Improvement Loops
Source: Building Applications with AI Agents (Michael Albada, O'Reilly 2025)

Covers: Component evaluation, holistic evaluation, OTel monitoring,
        shadow mode, canary deployments, A/B testing, improvement loops.
"""

import asyncio
import time
import uuid
import logging
from dataclasses import dataclass, field
from typing import Callable, Awaitable, Any
from enum import Enum

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Chapter 9 — Validation & Measurement
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EvalExample:
    input: str
    expected_output: str
    context: str = ""
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    example: EvalExample
    actual_output: str
    correctness: float
    faithfulness: float
    coherence: float
    latency_ms: float


class AgentEvaluator:
    """
    Holistic evaluator covering correctness, faithfulness, coherence,
    consistency, and hallucination detection.
    Plug in DeepEval / RAGAS / custom LLM-judge for real scoring.
    """

    def __init__(self, judge_llm=None):
        self.judge = judge_llm

    async def score_correctness(self, actual: str, expected: str) -> float:
        """Semantic similarity or exact match; 0-1."""
        raise NotImplementedError("Wire in your grader (e.g. DeepEval AnswerRelevancy).")

    async def score_faithfulness(self, actual: str, context: str) -> float:
        """Fraction of claims supported by context; 0-1."""
        raise NotImplementedError

    async def score_coherence(self, actual: str) -> float:
        """Is the output well-formed and internally consistent; 0-1."""
        raise NotImplementedError

    async def evaluate(
        self,
        agent_fn: Callable[[str], Awaitable[str]],
        dataset: list[EvalExample],
    ) -> list[EvalResult]:
        results = []
        for ex in dataset:
            t0 = time.perf_counter()
            actual = await agent_fn(ex.input)
            latency_ms = (time.perf_counter() - t0) * 1000

            result = EvalResult(
                example=ex,
                actual_output=actual,
                correctness=await self.score_correctness(actual, ex.expected_output),
                faithfulness=await self.score_faithfulness(actual, ex.context),
                coherence=await self.score_coherence(actual),
                latency_ms=latency_ms,
            )
            results.append(result)
        return results

    @staticmethod
    def aggregate(results: list[EvalResult]) -> dict:
        if not results:
            return {}
        n = len(results)
        return {
            "n": n,
            "avg_correctness": sum(r.correctness for r in results) / n,
            "avg_faithfulness": sum(r.faithfulness for r in results) / n,
            "avg_coherence": sum(r.coherence for r in results) / n,
            "avg_latency_ms": sum(r.latency_ms for r in results) / n,
            "p95_latency_ms": sorted(r.latency_ms for r in results)[int(0.95 * n)],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Chapter 10 — Monitoring in Production
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Span:
    """OpenTelemetry-inspired span for a single agent step."""
    trace_id: str
    span_id: str
    name: str
    start_time: float
    end_time: float = 0.0
    attributes: dict = field(default_factory=dict)
    status: str = "OK"
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000


class Tracer:
    """Minimal in-process tracer (replace with opentelemetry-sdk in production)."""

    def __init__(self):
        self._spans: list[Span] = []

    def start_span(self, name: str, trace_id: str | None = None) -> Span:
        span = Span(
            trace_id=trace_id or str(uuid.uuid4()),
            span_id=str(uuid.uuid4())[:8],
            name=name,
            start_time=time.perf_counter(),
        )
        self._spans.append(span)
        return span

    def end_span(self, span: Span, error: str | None = None) -> None:
        span.end_time = time.perf_counter()
        if error:
            span.status = "ERROR"
            span.error = error

    def export(self) -> list[dict]:
        return [
            {
                "trace_id": s.trace_id,
                "span_id": s.span_id,
                "name": s.name,
                "duration_ms": round(s.duration_ms, 2),
                "status": s.status,
                "error": s.error,
                **s.attributes,
            }
            for s in self._spans
        ]


class DeploymentPattern(str, Enum):
    SHADOW = "shadow"
    CANARY = "canary"
    FULL = "full"


class ShadowDeployment:
    """
    Run new agent version in shadow alongside production.
    Log divergences without affecting users.
    """

    def __init__(self, production_agent, shadow_agent, tracer: Tracer):
        self.production = production_agent
        self.shadow = shadow_agent
        self.tracer = tracer
        self._divergences: list[dict] = []

    async def run(self, query: str) -> str:
        # Production is authoritative — shadow runs concurrently but output is discarded
        prod_result, shadow_result = await asyncio.gather(
            self.production.run(query),
            self.shadow.run(query),
        )

        if prod_result != shadow_result:
            self._divergences.append({
                "query": query,
                "production": prod_result,
                "shadow": shadow_result,
            })
            logger.info("Shadow divergence detected for query: %s", query[:80])

        return prod_result   # always return production output

    @property
    def divergence_rate(self) -> float:
        total = len(self._divergences)
        return total  # expose raw count; caller divides by total requests


class CanaryDeployment:
    """
    Route a configurable % of traffic to the new agent.
    Automatically roll back if error rate spikes.
    """

    def __init__(self, stable_agent, canary_agent, canary_pct: float = 0.10):
        self.stable = stable_agent
        self.canary = canary_agent
        self.canary_pct = canary_pct
        self._canary_errors = 0
        self._canary_calls = 0
        self._rolled_back = False

    async def run(self, query: str) -> str:
        import random
        use_canary = not self._rolled_back and random.random() < self.canary_pct

        if use_canary:
            self._canary_calls += 1
            try:
                result = await self.canary.run(query)
            except Exception as e:
                self._canary_errors += 1
                self._check_rollback()
                result = await self.stable.run(query)
        else:
            result = await self.stable.run(query)

        return result

    def _check_rollback(self) -> None:
        if self._canary_calls >= 20:
            error_rate = self._canary_errors / self._canary_calls
            if error_rate > 0.10:
                logger.warning("Canary error rate %.0f%% — rolling back!", error_rate * 100)
                self._rolled_back = True


# ═══════════════════════════════════════════════════════════════════════════════
# Chapter 11 — Improvement Loops
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class FeedbackRecord:
    run_id: str
    input: str
    output: str
    label: str     # "positive" | "negative" | "neutral"
    notes: str = ""
    timestamp: float = field(default_factory=time.time)


class FeedbackPipeline:
    """
    Collect, aggregate, and surface improvement signals from user feedback.
    """

    def __init__(self):
        self._records: list[FeedbackRecord] = []

    def record(self, run_id: str, inp: str, output: str, label: str, notes: str = "") -> None:
        self._records.append(FeedbackRecord(
            run_id=run_id, input=inp, output=output, label=label, notes=notes,
        ))

    def negative_examples(self) -> list[FeedbackRecord]:
        return [r for r in self._records if r.label == "negative"]

    def positive_examples(self) -> list[FeedbackRecord]:
        return [r for r in self._records if r.label == "positive"]

    def summary(self) -> dict:
        total = len(self._records)
        if not total:
            return {}
        pos = sum(1 for r in self._records if r.label == "positive")
        neg = sum(1 for r in self._records if r.label == "negative")
        return {
            "total": total,
            "positive_rate": pos / total,
            "negative_rate": neg / total,
            "negative_count": neg,
        }

    def to_eval_dataset(self) -> list[EvalExample]:
        """Convert positive examples into a golden eval dataset."""
        return [
            EvalExample(input=r.input, expected_output=r.output)
            for r in self.positive_examples()
        ]


class ABTest:
    """
    Simple A/B test: route traffic 50/50, accumulate metrics, declare winner.
    Replace metric with your real scoring function.
    """

    def __init__(self, agent_a, agent_b, metric_fn: Callable[[str, str], float]):
        self.agents = {"A": agent_a, "B": agent_b}
        self.metric_fn = metric_fn
        self._scores: dict[str, list[float]] = {"A": [], "B": []}
        self._calls: dict[str, int] = {"A": 0, "B": 0}

    async def run(self, query: str, expected: str) -> tuple[str, str]:
        import random
        variant = random.choice(["A", "B"])
        output = await self.agents[variant].run(query)
        score = self.metric_fn(output, expected)
        self._scores[variant].append(score)
        self._calls[variant] += 1
        return variant, output

    def winner(self) -> str | None:
        """Return winning variant only if each has ≥30 samples."""
        if any(len(s) < 30 for s in self._scores.values()):
            return None
        avg = {v: sum(s) / len(s) for v, s in self._scores.items() if s}
        return max(avg, key=avg.__getitem__)

    def report(self) -> dict:
        return {
            v: {"calls": self._calls[v], "avg_score": sum(s) / len(s) if s else 0}
            for v, s in self._scores.items()
        }
