"""
Multi-Agent Systems — Chapter 6: Knowledge and Memory
Source: Building Applications with AI Agents (Michael Albada, O'Reilly 2025)

Covers: Short-term (context window), Long-term (vector store),
        Semantic memory, GraphRAG, Note-taking, Experience memory.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any


# —— 1. Short-term: Context window manager ————————————
@dataclass
class Turn:
    role: str        # "user" | "assistant" | "tool"
    content: str
    tokens: int = 0


class ContextWindowManager:
    """
    Sliding-window context manager that trims oldest turns when the
    token budget is exceeded. Preserves the system prompt always.
    """

    def __init__(self, max_tokens: int = 8_000, system_prompt: str = ""):
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self._turns: list[Turn] = []

    def _estimate_tokens(self, text: str) -> int:
        """Rough heuristic: ~4 chars per token."""
        return max(1, len(text) // 4)

    def add(self, role: str, content: str) -> None:
        tokens = self._estimate_tokens(content)
        self._turns.append(Turn(role=role, content=content, tokens=tokens))
        self._trim()

    def _trim(self) -> None:
        system_tokens = self._estimate_tokens(self.system_prompt)
        used = system_tokens + sum(t.tokens for t in self._turns)
        while used > self.max_tokens and len(self._turns) > 1:
            removed = self._turns.pop(0)
            used -= removed.tokens

    def to_messages(self) -> list[dict]:
        msgs = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.extend({"role": t.role, "content": t.content} for t in self._turns)
        return msgs

    @property
    def turn_count(self) -> int:
        return len(self._turns)


# —— 2. Long-term: Vector store memory —————————————————
@dataclass
class Memory:
    id: str
    content: str
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


class VectorMemoryStore:
    """
    Semantic long-term memory backed by a vector database.
    Replace db / embedder calls with your real implementations.
    """

    def __init__(self, embedder, db, namespace: str = "default"):
        self.embedder = embedder
        self.db = db
        self.namespace = namespace

    async def store(self, content: str, metadata: dict | None = None) -> str:
        import uuid
        mem_id = str(uuid.uuid4())
        emb = await self.embedder.embed_query(content)
        await self.db.upsert(
            id=mem_id,
            embedding=emb,
            content=content,
            metadata={**(metadata or {}), "namespace": self.namespace},
        )
        return mem_id

    async def recall(self, query: str, k: int = 5) -> list[Memory]:
        q_emb = await self.embedder.embed_query(query)
        hits = await self.db.search(q_emb, k=k, where={"namespace": self.namespace})
        return [Memory(id=h["id"], content=h["content"], metadata=h.get("metadata", {})) for h in hits]

    async def forget(self, mem_id: str) -> None:
        await self.db.delete(mem_id)


# —— 3. Experience / Exemplar memory ———————————————————
@dataclass
class Episode:
    """A stored (input, output) pair used as a few-shot exemplar."""
    input: str
    output: str
    score: float = 1.0   # quality rating; used to filter poor exemplars
    tags: list[str] = field(default_factory=list)


class ExperienceMemory:
    """
    Nonparametric exemplar learning (Reflexion-style).
    Store successful episodes; retrieve similar ones as in-context examples.
    """

    def __init__(self, vector_store: VectorMemoryStore, min_score: float = 0.7):
        self.store = vector_store
        self.min_score = min_score

    async def record(self, episode: Episode) -> None:
        if episode.score < self.min_score:
            return   # only store high-quality episodes
        payload = json.dumps({"input": episode.input, "output": episode.output, "score": episode.score})
        await self.store.store(payload, metadata={"tags": episode.tags, "score": episode.score})

    async def retrieve_exemplars(self, query: str, k: int = 3) -> list[Episode]:
        memories = await self.store.recall(query, k=k)
        episodes = []
        for m in memories:
            try:
                data = json.loads(m.content)
                episodes.append(Episode(**data))
            except (json.JSONDecodeError, TypeError):
                continue
        return episodes

    def format_few_shot(self, episodes: list[Episode]) -> str:
        if not episodes:
            return ""
        parts = [f"Example {i+1}:\nInput: {e.input}\nOutput: {e.output}" for i, e in enumerate(episodes)]
        return "Here are similar past examples:\n\n" + "\n\n".join(parts) + "\n\n"


# —— 4. Note-taking memory —————————————————————————————
class NoteTaker:
    """
    Structured note accumulation during a long agent run.
    Useful for: research agents, multi-step analysis, report drafting.
    """

    def __init__(self):
        self._notes: dict[str, list[str]] = {}   # category → [note, ...]

    def add(self, note: str, category: str = "general") -> None:
        self._notes.setdefault(category, []).append(note)

    def get(self, category: str | None = None) -> list[str]:
        if category:
            return self._notes.get(category, [])
        return [note for notes in self._notes.values() for note in notes]

    def as_context(self) -> str:
        sections = []
        for cat, notes in self._notes.items():
            sections.append(f"[{cat.upper()}]\n" + "\n".join(f"- {n}" for n in notes))
        return "\n\n".join(sections)

    def clear(self, category: str | None = None) -> None:
        if category:
            self._notes.pop(category, None)
        else:
            self._notes.clear()


# —— 5. Knowledge graph (GraphRAG) stub ————————————————
@dataclass
class Node:
    id: str
    label: str
    properties: dict = field(default_factory=dict)


@dataclass
class Edge:
    source_id: str
    target_id: str
    relation: str


class KnowledgeGraph:
    """
    In-memory knowledge graph for small-scale use.
    For production: wire to Neo4j, Nebula, or Amazon Neptune.
    """

    def __init__(self):
        self._nodes: dict[str, Node] = {}
        self._edges: list[Edge] = []

    def add_node(self, node: Node) -> None:
        self._nodes[node.id] = node

    def add_edge(self, edge: Edge) -> None:
        self._edges.append(edge)

    def neighbors(self, node_id: str, hops: int = 1) -> list[Node]:
        visited = {node_id}
        frontier = {node_id}
        for _ in range(hops):
            next_frontier = set()
            for edge in self._edges:
                if edge.source_id in frontier and edge.target_id not in visited:
                    next_frontier.add(edge.target_id)
                    visited.add(edge.target_id)
                elif edge.target_id in frontier and edge.source_id not in visited:
                    next_frontier.add(edge.source_id)
                    visited.add(edge.source_id)
            frontier = next_frontier
        return [self._nodes[nid] for nid in visited - {node_id} if nid in self._nodes]

    def subgraph_context(self, node_id: str, hops: int = 2) -> str:
        center = self._nodes.get(node_id)
        if not center:
            return ""
        neighbors = self.neighbors(node_id, hops)
        lines = [f"Entity: {center.label} (id={center.id})"]
        relevant_edges = [
            e for e in self._edges
            if e.source_id == node_id or e.target_id == node_id
        ]
        for e in relevant_edges:
            src = self._nodes.get(e.source_id)
            tgt = self._nodes.get(e.target_id)
            if src and tgt:
                lines.append(f"  {src.label} --[{e.relation}]--> {tgt.label}")
        return "\n".join(lines)
