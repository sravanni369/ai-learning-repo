"""
RAG Technique #30 — Microsoft GraphRAG
Category: Advanced Architecture | Type: Community + graph summarization
Key Feature: Community summaries + local retrieval for global questions
"""


async def run(question: str) -> str:
    # 1. Select relevant knowledge-graph communities for the question
    communities = await graph.select_communities(question)

    # 2. Fetch pre-computed community summaries (generated offline)
    summaries = await community_store.fetch_summaries(communities)

    # 3. Standard local chunk retrieval for fine-grained evidence
    local_hits = await retriever.search(question, k=8)

    # 4. Combine global (summaries) + local (chunks) context
    ctx = summaries + local_hits

    return await llm.generate(answer_prompt(question, ctx))
