"""
RAG Technique #11 — Relevant Segment Extraction
Category: Context Enrichment | Type: Context selection / Extraction
Key Feature: Span-level extraction after retrieval
"""

from pydantic_ai import Agent


agent = Agent("openai:gpt-4o-mini", system_prompt="Extract only the relevant spans.")

@agent.tool
async def retrieve_docs(query: str, k: int = 8) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_documents(q_emb, k)


async def extract_spans(query: str, doc_text: str) -> str:
    return await llm.generate(
        f"Extract minimal supporting spans for: {query}\n\n{doc_text}"
    )


def format_prompt(question: str, spans: list[str]) -> str:
    ctx_text = "\n\n".join(spans)
    return f"Relevant spans:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    docs = await retrieve_docs(question, k=8)
    spans = [await extract_spans(question, d["content"]) for d in docs]
    return await agent.run(format_prompt(question, spans))
