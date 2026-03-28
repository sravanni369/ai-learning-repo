"""
RAG Technique #01 — Agentic RAG with Contextual AI
Category: Key Collaboration | Type: Agentic / Orchestrated RAG
Key Feature: Tool-using agent + parsing/reranking + grounded generation + checks
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt=(
        "Choose tools to retrieve strong evidence. "
        "Prefer full-doc when chunks are insufficient."
    ),
)


@agent.tool
async def search_knowledge_base(query: str, limit: int = 8) -> list[dict]:
    """Semantic search over chunks (optionally hybrid with BM25)."""
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, limit)


@agent.tool
async def retrieve_full_document(title: str) -> str:
    """Fetch full document text for deep context."""
    doc = await db.get_document_by_title(title)
    return f"{doc['title']}\n\n{doc['content']}"


def needs_full_doc(question: str, chunks: list[dict]) -> bool:
    """Heuristic: if chunks are too few or too short, fetch full doc."""
    return len(chunks) < 3 or all(len(c.get("content", "")) < 200 for c in chunks)

def guess_title(chunks: list[dict]) -> str:
    return chunks[0].get("title", "") if chunks else ""


def rerank(question: str, context: list) -> list:
    """Placeholder reranker — replace with bge-reranker / Cohere."""
    return context


def format_prompt(question: str, context: list) -> str:
    ctx_text = "\n\n".join(
        c if isinstance(c, str) else c.get("content", "") for c in context
    )
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    chunks = await search_knowledge_base(question, limit=8)

    if needs_full_doc(question, chunks):
        title = guess_title(chunks)
        full_doc = await retrieve_full_document(title)
        context = [full_doc]
    else:
        context = chunks

    context = rerank(question, context)[:6]
    return await agent.run(format_prompt(question, context))
