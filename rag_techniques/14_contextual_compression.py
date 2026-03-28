"""
RAG Technique #14 — Contextual Compression
Category: Context Enrichment | Type: Compression / Summarization for retrieval
Key Feature: Query-aware compression
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Compress context before answering.",
)


@agent.tool
async def retrieve(query: str, k: int = 10) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, k)


async def compress(query: str, chunk: str) -> str:
    return await llm.generate(
        f"Compress for answering '{query}'. Keep only relevant facts:\n\n{chunk}"
    )


def format_prompt(question: str, compressed: list[str]) -> str:
    ctx_text = "\n\n".join(compressed)
    return f"Compressed context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    raw = await retrieve(question, k=10)
    compressed = [await compress(question, c["content"]) for c in raw]
    return await agent.run(format_prompt(question, compressed))
