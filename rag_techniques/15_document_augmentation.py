"""
RAG Technique #15 — Document Augmentation
Category: Context Enrichment | Type: Synthetic data augmentation for retrieval
Key Feature: Index-time augmentation with synthetic questions
"""


def chunk_text(text: str, size: int = 800, overlap: int = 80) -> list[str]:
    tokens = text.split()
    return [
        " ".join(tokens[i : i + size])
        for i in range(0, len(tokens), size - overlap)
    ]


async def augment(doc_text: str) -> str:
    """Append LLM-generated questions to boost retrievability."""
    qs = await llm.generate_list(
        f"Generate 5 likely user questions answered by this text:\n\n{doc_text}"
    )
    return doc_text + "\n\nPossible questions:\n" + "\n".join(qs)


async def ingest(doc_id: str, doc_text: str):
    enriched = await augment(doc_text)
    for chunk in chunk_text(enriched, size=800, overlap=80):
        await db.upsert_chunk(
            chunk_id=f"{doc_id}:{hash(chunk)}",
            content=chunk,
        )
