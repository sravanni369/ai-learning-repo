"""
RAG Technique #26 — DeepEval
Category: Evaluation | Type: RAG evaluation framework
Key Feature: Automated RAG testing harness for metrics and regression testing
"""

from dataclasses import dataclass
from typing import Callable


@dataclass
class Example:
    question: str
    reference: str
    context: str


@dataclass
class RAGScores:
    correctness: float
    faithfulness: float
    relevancy: float


def correctness(prediction: str, reference: str) -> float:
    """Semantic similarity or exact-match score — plug in your grader."""
    raise NotImplementedError


def faithfulness(prediction: str, context: str) -> float:
    """Fraction of claims in prediction that are supported by context."""
    raise NotImplementedError


def relevancy(question: str, prediction: str) -> float:
    """How well the answer addresses the question."""
    raise NotImplementedError


def aggregate(scores: list[RAGScores]) -> dict:
    n = len(scores)
    return {
        "correctness": sum(s.correctness for s in scores) / n,
        "faithfulness": sum(s.faithfulness for s in scores) / n,
        "relevancy": sum(s.relevancy for s in scores) / n,
    }


def evaluate_rag(rag_fn: Callable, dataset: list[Example]) -> dict:
    scores = []
    for ex in dataset:
        pred = rag_fn(ex.question)
        scores.append(
            RAGScores(
                correctness=correctness(pred, ex.reference),
                faithfulness=faithfulness(pred, ex.context),
                relevancy=relevancy(ex.question, pred),
            )
        )
    return aggregate(scores)


# Usage:
# report = evaluate_rag(my_rag_system.answer, golden_dataset)
# print(report)
