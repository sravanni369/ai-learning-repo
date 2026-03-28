"""
RAG Technique #03 — RAG with CSV Files
Category: Foundational | Type: Standard RAG (structured source)
Key Feature: Row-wise indexing + metadata filters
"""

import pandas as pd
from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Answer using retrieved rows as evidence.",
)


def row_to_text(row: dict) -> str:
    return "\n".join([f"{k}: {v}" for k, v in row.items()])


async def ingest_csv(path: str):
    df = pd.read_csv(path)
    for i, r in df.iterrows():
        await db.upsert_chunk(
            chunk_id=f"row:{i}",
            content=row_to_text(r.to_dict()),
            metadata={"row": int(i)},
        )


@agent.tool
async def search_rows(query: str, k: int = 6) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, k)


def format_prompt(question: str, rows: list[dict]) -> str:
    ctx_text = "\n\n".join(r.get("content", "") for r in rows)
    return f"Rows:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    rows = await search_rows(question, k=6)
    return await agent.run(format_prompt(question, rows))
