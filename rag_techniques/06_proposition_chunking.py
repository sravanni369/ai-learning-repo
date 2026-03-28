"""
RAG Technique #06 — Proposition Chunking
Category: Foundational | Type: Chunking / Knowledge extraction
Key Feature: LLM-assisted proposition extraction
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Answer using proposition-level evidence.",
)


async def extract_propositions(text: str) -> list[str]:
    """Turn text into atomic factual statements via LLM."""
    return await llm.generate_list(f"Extract factual propositions:\n\n{text}")


async def ingest(doc_text: str, doc_id: str):
    props = await extract_propositions(doc_text)
    for i, p in enumerate(props):
        await db.upsert_chunk(
            chunk_id=f"{doc_id}:prop:{i}",
            content=p,
            metadata={"doc_id": doc_id},
        )


@agent.tool
async def search_props(query: str, k: int = 12) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, k)


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n".join(c.get("content", "") for c in context)
    return f"Evidence:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    ctx = await search_props(question, k=12)
    return await agent.run(format_prompt(question, ctx))
