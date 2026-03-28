"""
RAG Technique #05 — Optimizing Chunk Sizes
Category: Foundational | Type: Chunking / Indexing
Key Feature: Chunk/overlap tuning with offline eval
"""


def chunk(corpus: list[str], size: int, overlap: int) -> list[str]:
    """Fixed-size chunker with overlap."""
    chunks = []
    for text in corpus:
        tokens = text.split()
        for i in range(0, len(tokens), size - overlap):
            chunks.append(" ".join(tokens[i : i + size]))
    return chunks


def build_vector_index(chunks: list[str]):
    """Placeholder: build and return a vector index from chunks."""
    raise NotImplementedError("Wire up your vector DB here.")


def evaluate(index, queries: list[str]) -> float:
    """Placeholder: return a retrieval quality score."""
    raise NotImplementedError("Implement RAGAS / DeepEval evaluation.")


def pick_best(results: dict) -> int:
    return max(results, key=results.get)


def tune_chunking(
    corpus: list[str],
    queries: list[str],
    sizes: list[int] = (256, 512, 800, 1200),
) -> int:
    results = {}
    for sz in sizes:
        chunks = chunk(corpus, size=sz, overlap=sz // 10)
        index = build_vector_index(chunks)
        results[sz] = evaluate(index, queries)
    return pick_best(results)
