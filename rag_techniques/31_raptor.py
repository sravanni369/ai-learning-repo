"""
RAG Technique #31 — RAPTOR
Category: Advanced Architecture | Type: Tree-organized retrieval (recursive summaries)
Key Feature: Recursive summarization tree enabling multi-level retrieval
"""


async def build_raptor_tree(docs: list[str]) -> None:
    """
    Offline: recursively cluster and summarize documents into a tree index.
    Leaf nodes  = original chunks
    Parent nodes = summaries of their children
    Root node   = corpus-level summary
    """
    # Step 1: embed all leaf chunks
    # Step 2: cluster with GMM / k-means
    # Step 3: summarize each cluster → new node
    # Step 4: repeat until single root
    raise NotImplementedError("Wire up your clustering + summarizer.")


async def run(question: str) -> str:
    # Search the summary tree top-down
    node = await tree_index.search(question, level="summary", k=1)

    # Drill down from the best summary node to relevant leaf chunks
    leaves = await tree_index.drill_down(node, question, max_leaves=10)

    return await llm.generate(answer_prompt(question, leaves))
