"""
Multi-Agent Systems — Chapter 4: Tool Use
Source: Building Applications with AI Agents (Michael Albada, O'Reilly 2025)

Covers: Local tools, API tools, MCP, stateful tools,
        standard / semantic / hierarchical tool selection.
"""

import asyncio
import inspect
from dataclasses import dataclass
from typing import Callable, Awaitable, Any


# —— Tool registry ——————————————————————————————————————
@dataclass
class ToolSpec:
    name: str
    description: str
    fn: Callable[..., Awaitable[Any]]
    embedding: list[float] | None = None   # populated at registration time


class ToolRegistry:
    def __init__(self, embedder=None):
        self._tools: dict[str, ToolSpec] = {}
        self._embedder = embedder

    def register(self, description: str):
        """Decorator to register an async function as a tool."""
        def decorator(fn: Callable):
            spec = ToolSpec(name=fn.__name__, description=description, fn=fn)
            self._tools[fn.__name__] = spec
            return fn
        return decorator

    async def embed_all(self):
        """Pre-compute description embeddings for semantic selection."""
        if not self._embedder:
            raise RuntimeError("No embedder configured.")
        for spec in self._tools.values():
            spec.embedding = await self._embedder.embed_query(spec.description)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def all(self) -> list[ToolSpec]:
        return list(self._tools.values())


# —— Example local tools ——————————————————————————————
registry = ToolRegistry()


@registry.register("Search the web for current information given a query string.")
async def web_search(query: str) -> list[str]:
    """Placeholder: replace with real search API (Tavily, Serper, etc.)"""
    raise NotImplementedError


@registry.register("Run a Python code snippet and return stdout.")
async def python_repl(code: str) -> str:
    """Placeholder: replace with sandboxed code executor."""
    raise NotImplementedError


@registry.register("Read a file from disk and return its text contents.")
async def read_file(path: str) -> str:
    with open(path) as f:
        return f.read()


@registry.register("Write text content to a file at the given path.")
async def write_file(path: str, content: str) -> str:
    with open(path, "w") as f:
        f.write(content)
    return f"Written {len(content)} chars to {path}"


# —— Tool selection strategies ——————————————————————————
class StandardToolSelector:
    """
    Strategy 1: LLM picks tools by name from a static list.
    Fast, cheap, works well when tool count < 10.
    """

    def __init__(self, llm, registry: ToolRegistry):
        self.llm = llm
        self.registry = registry

    async def select(self, query: str, top_k: int = 3) -> list[ToolSpec]:
        tool_list = "\n".join(
            f"- {t.name}: {t.description}" for t in self.registry.all()
        )
        raw = await self.llm.generate_list(
            f"Select up to {top_k} tools to answer this query.\n"
            f"Query: {query}\n\nAvailable tools:\n{tool_list}\n\n"
            "Reply with tool names only, one per line."
        )
        return [self.registry.get(name) for name in raw if self.registry.get(name)]


class SemanticToolSelector:
    """
    Strategy 2: Embed the query, find nearest tool descriptions.
    Scales to hundreds of tools without bloating the prompt.
    """

    def __init__(self, embedder, registry: ToolRegistry):
        self.embedder = embedder
        self.registry = registry

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        import math
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x**2 for x in a))
        norm_b = math.sqrt(sum(x**2 for x in b))
        return dot / (norm_a * norm_b + 1e-9)

    async def select(self, query: str, top_k: int = 3) -> list[ToolSpec]:
        q_emb = await self.embedder.embed_query(query)
        scored = [
            (t, self._cosine(q_emb, t.embedding))
            for t in self.registry.all()
            if t.embedding is not None
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [t for t, _ in scored[:top_k]]


class HierarchicalToolSelector:
    """
    Strategy 3: Route to a tool category first, then select within category.
    Best for very large tool sets (100+) split across domains.
    """

    def __init__(self, llm, categories: dict[str, ToolRegistry]):
        self.llm = llm
        self.categories = categories   # {"search": ToolRegistry, "code": ToolRegistry, ...}

    async def select(self, query: str) -> list[ToolSpec]:
        category_list = "\n".join(f"- {k}" for k in self.categories)
        category = await self.llm.classify(
            query, labels=list(self.categories.keys())
        )
        sub_registry = self.categories.get(category)
        if not sub_registry:
            return []

        selector = StandardToolSelector(self.llm, sub_registry)
        return await selector.select(query)


# —— Tool execution topologies ——————————————————————————
async def sequential_execution(tools: list[ToolSpec], inputs: list[str]) -> list[Any]:
    """Execute tools one after another; output of step N feeds step N+1."""
    results = []
    prev = None
    for tool, inp in zip(tools, inputs):
        effective_inp = str(prev) if prev is not None else inp
        result = await tool.fn(effective_inp)
        results.append(result)
        prev = result
    return results


async def parallel_execution(tools: list[ToolSpec], inputs: list[str]) -> list[Any]:
    """Execute all tools concurrently — no data dependency between them."""
    return await asyncio.gather(*[t.fn(i) for t, i in zip(tools, inputs)])


# —— Stateful tool example —————————————————————————————
class StatefulMemoryTool:
    """
    A tool that maintains state across multiple agent turns.
    Useful for: note-taking, running totals, multi-turn form filling.
    """

    def __init__(self):
        self._notes: list[str] = []

    async def add_note(self, note: str) -> str:
        self._notes.append(note)
        return f"Note saved ({len(self._notes)} total)."

    async def get_notes(self) -> list[str]:
        return list(self._notes)

    async def clear(self) -> str:
        self._notes.clear()
        return "Notes cleared."


# —— MCP (Model Context Protocol) stub —————————————————
class MCPClient:
    """
    Minimal stub illustrating how to integrate an MCP server.
    Real implementation: use the `mcp` Python SDK.
    """

    def __init__(self, server_url: str):
        self.server_url = server_url

    async def list_tools(self) -> list[dict]:
        """Fetch available tools from the MCP server."""
        raise NotImplementedError("Use the mcp SDK: client.list_tools()")

    async def call_tool(self, tool_name: str, arguments: dict) -> Any:
        """Invoke a remote tool via MCP."""
        raise NotImplementedError("Use the mcp SDK: client.call_tool(name, arguments)")
