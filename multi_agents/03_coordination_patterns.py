"""
Multi-Agent Systems — Chapter 8: From One Agent to Many
Source: Building Applications with AI Agents (Michael Albada, O'Reilly 2025)

Covers: Democratic, Manager, Hierarchical coordination,
        Actor-Critic, Swarms, Agent-to-Agent communication.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any
from enum import Enum


# —— Shared message types ——————————————————————————————
class MessageType(str, Enum):
    TASK = "task"
    RESULT = "result"
    VOTE = "vote"
    CRITIQUE = "critique"
    BROADCAST = "broadcast"


@dataclass
class Message:
    sender: str
    recipient: str          # agent name or "broadcast"
    type: MessageType
    content: Any
    metadata: dict = field(default_factory=dict)


# —— 1. Democratic Coordination ————————————————————————
class DemocraticCoordinator:
    """
    Each agent votes; majority answer wins.
    Best for: factual Q&A, classification, reducing single-model bias.
    """

    def __init__(self, agents: list):
        self.agents = agents

    async def run(self, query: str) -> str:
        # All agents answer independently
        answers = await asyncio.gather(*[a.run(query) for a in self.agents])

        # Tally votes (simple string majority)
        tally: dict[str, int] = {}
        for ans in answers:
            tally[ans] = tally.get(ans, 0) + 1

        winner = max(tally, key=tally.__getitem__)
        return winner

    async def run_with_confidence(self, query: str) -> tuple[str, float]:
        answers = await asyncio.gather(*[a.run(query) for a in self.agents])
        tally: dict[str, int] = {}
        for ans in answers:
            tally[ans] = tally.get(ans, 0) + 1
        winner = max(tally, key=tally.__getitem__)
        confidence = tally[winner] / len(answers)
        return winner, confidence


# —— 2. Manager Coordination ——————————————————————————
class ManagerAgent:
    """
    A single manager LLM decomposes the task and dispatches sub-tasks to workers.
    Best for: structured workflows where task decomposition is clear.
    """

    def __init__(self, llm, workers: dict[str, Any]):
        self.llm = llm
        self.workers = workers   # {worker_name: agent_instance}

    async def _dispatch_plan(self, query: str) -> list[dict]:
        """Return a list of {worker, subtask} dicts."""
        return await self.llm.generate_json(
            f"Break this task into sub-tasks for available workers.\n"
            f"Task: {query}\n"
            f"Workers: {list(self.workers.keys())}\n"
            "Return JSON array: [{{worker: str, subtask: str}}]"
        )

    async def run(self, query: str) -> str:
        plan = await self._dispatch_plan(query)

        # Execute each sub-task on the assigned worker (parallel when possible)
        results = await asyncio.gather(*[
            self.workers[step["worker"]].run(step["subtask"])
            for step in plan
            if step["worker"] in self.workers
        ])

        # Manager synthesises results
        synthesis_prompt = (
            f"Synthesise these worker results for the original task: {query}\n\n"
            + "\n".join(f"- {r}" for r in results)
        )
        return await self.llm.generate(synthesis_prompt)


# —— 3. Hierarchical Coordination ——————————————————————
class HierarchicalSystem:
    """
    Multi-level hierarchy: top manager → mid managers → workers.
    Best for: enterprise-scale tasks with distinct domains/departments.
    """

    def __init__(self, top_manager: ManagerAgent, sub_systems: dict[str, "HierarchicalSystem | ManagerAgent"]):
        self.top_manager = top_manager
        self.sub_systems = sub_systems

    async def run(self, query: str) -> str:
        # Top manager plans and routes to sub-systems
        plan = await self.top_manager._dispatch_plan(query)

        results = []
        for step in plan:
            domain = step.get("worker")
            subtask = step.get("subtask")
            sub = self.sub_systems.get(domain)
            if sub:
                result = await sub.run(subtask)
                results.append(result)

        return await self.top_manager.llm.generate(
            f"Final synthesis for: {query}\n\n" + "\n".join(results)
        )


# —— 4. Actor-Critic Coordination ——————————————————————
class ActorCriticSystem:
    """
    Actor generates; Critic evaluates and requests improvements.
    Best for: iterative refinement, code generation, content quality.
    """

    def __init__(self, actor, critic, max_rounds: int = 3):
        self.actor = actor
        self.critic = critic
        self.max_rounds = max_rounds

    async def run(self, query: str) -> str:
        draft = await self.actor.run(query)
        history = [draft]

        for _ in range(self.max_rounds):
            critique = await self.critic.evaluate(query, draft)

            if critique.get("approved", False):
                break

            feedback = critique.get("feedback", "")
            draft = await self.actor.revise(query, draft, feedback)
            history.append(draft)

        return draft


# —— 5. Swarm ——————————————————————————————————————————
class SwarmAgent:
    """Single agent in a swarm — can hand off to peers."""

    def __init__(self, name: str, llm, speciality: str):
        self.name = name
        self.llm = llm
        self.speciality = speciality
        self._peers: dict[str, "SwarmAgent"] = {}

    def register_peer(self, agent: "SwarmAgent"):
        self._peers[agent.name] = agent

    async def handle(self, query: str, context: str = "") -> str:
        prompt = (
            f"You specialise in {self.speciality}.\n"
            f"Context so far: {context}\n"
            f"Query: {query}\n\n"
            f"Either answer or hand off: HANDOFF:<agent_name>:<reason>"
        )
        response = await self.llm.generate(prompt)

        if response.startswith("HANDOFF:"):
            _, peer_name, reason = response.split(":", 2)
            peer = self._peers.get(peer_name.strip())
            if peer:
                return await peer.handle(query, context=f"{context}\n{self.name}: {reason}")

        return response


class Swarm:
    """
    Autonomous network of agents that hand off work based on speciality.
    Best for: open-ended tasks where the needed expertise isn't known upfront.
    """

    def __init__(self, agents: list[SwarmAgent]):
        self.agents = {a.name: a for a in agents}
        # Register all peers with each other
        for agent in agents:
            for peer in agents:
                if peer.name != agent.name:
                    agent.register_peer(peer)

    async def run(self, query: str, entry_agent: str) -> str:
        agent = self.agents.get(entry_agent)
        if not agent:
            raise ValueError(f"Entry agent '{entry_agent}' not found in swarm.")
        return await agent.handle(query)


# —— 6. Agent-to-Agent (A2A) messaging —————————————————
class MessageBroker:
    """
    Simple in-process pub/sub message broker.
    In production: replace with Redis, RabbitMQ, or a cloud message bus.
    """

    def __init__(self):
        self._queues: dict[str, asyncio.Queue] = {}

    def register(self, agent_name: str):
        self._queues[agent_name] = asyncio.Queue()

    async def send(self, message: Message):
        if message.recipient == "broadcast":
            for q in self._queues.values():
                await q.put(message)
        elif message.recipient in self._queues:
            await self._queues[message.recipient].put(message)

    async def receive(self, agent_name: str, timeout: float = 5.0) -> Message | None:
        try:
            return await asyncio.wait_for(
                self._queues[agent_name].get(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            return None


# —— Quick smoke test ——————————————————————————————————
if __name__ == "__main__":
    broker = MessageBroker()
    broker.register("agent_a")
    broker.register("agent_b")

    async def demo():
        await broker.send(Message(
            sender="agent_a",
            recipient="agent_b",
            type=MessageType.TASK,
            content="Summarise Q3 results",
        ))
        msg = await broker.receive("agent_b")
        print(f"agent_b received: {msg}")

    asyncio.run(demo())
