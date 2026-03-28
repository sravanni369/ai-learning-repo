"""
RAG Technique #29 — Graph RAG with LangChain
Category: Advanced Architecture | Type: Graph-augmented retrieval
Key Feature: Graph traversal + vector search for multi-hop questions
"""

from pydantic_ai import Agent


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Use graph traversal + retrieval for multi-hop questions.",
)


@agent.tool
async def extract_entities(question: str) -> list[str]:
    """Extract key named entities from the question."""
    return await llm.generate_list(f"List key entities in: {question}")


@agent.tool
async def graph_neighbors(entities: list[str], hops: int = 2) -> list[str]:
    """Expand entities through the knowledge graph."""
    seeds = await graph.lookup_nodes(entities)
    return await graph.traverse(seeds, hops=hops)


@agent.tool
async def retrieve_from_nodes(
    question: str,
    node_ids: list[str],
    k: int = 10,
) -> list[dict]:
    """Vector search scoped to graph-identified nodes."""
    return await vector_db.search(question, k=k, where={"node_id": node_ids})


def format_prompt(question: str, context: list[dict]) -> str:
    ctx_text = "\n\n".join(c.get("content", "") for c in context)
    return f"Context:\n{ctx_text}\n\nQuestion: {question}"


async def run(question: str) -> str:
    ents = await extract_entities(question)
    nodes = await graph_neighbors(ents, hops=2)
    ctx = await retrieve_from_nodes(question, nodes, k=10)
    return await agent.run(format_prompt(question, ctx[:6]))
