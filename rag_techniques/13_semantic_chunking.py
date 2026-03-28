"""
RAG Technique #13 — Semantic Chunking
Category: Context Enrichment | Type: Chunking (semantic boundaries)
Key Feature: Boundary-aware chunking
"""

import numpy as np


def split_sentences(text: str) -> list[str]:
    """Basic sentence splitter — swap with spaCy/NLTK for production."""
    import re
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def segment_by_similarity(
    sentences: list[str],
    threshold: float = 0.75,
) -> list[list[str]]:
    """
    Group consecutive sentences while cosine similarity stays above threshold.
    Replace `mock_embed` with your real embedding call.
    """
    if not sentences:
        return []

    def mock_embed(s: str) -> list[float]:
        # Placeholder — replace with embedder.embed_query(s)
        return [hash(w) % 100 / 100.0 for w in s.split()[:10]]

    groups: list[list[str]] = [[sentences[0]]]
    prev_emb = mock_embed(sentences[0])

    for sent in sentences[1:]:
        curr_emb = mock_embed(sent)
        if cosine_similarity(prev_emb, curr_emb) >= threshold:
            groups[-1].append(sent)
        else:
            groups.append([sent])
        prev_emb = curr_emb

    return groups


def semantic_chunks(text: str, threshold: float = 0.75) -> list[str]:
    sentences = split_sentences(text)
    groups = segment_by_similarity(sentences, threshold)
    return [" ".join(g) for g in groups]


def build_index(docs: list[str]):
    """Build vector index from semantically chunked docs."""
    chunks = []
    for d in docs:
        chunks.extend(semantic_chunks(d))
    return build_vector_index(chunks)  # wire up your vector DB
