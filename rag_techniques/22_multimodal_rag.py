"""
RAG Technique #22 — Multi-modal RAG with Captioning
Category: Advanced Retrieval | Type: Multimodal RAG
Key Feature: Caption/vision embeddings + text retrieval
"""

from pydantic_ai import Agent
from dataclasses import dataclass
from typing import Any


@dataclass
class Image:
    id: str
    data: Any  # raw bytes or PIL Image


agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Answer using both text and image evidence.",
)


async def ingest_image(img: Image):
    """Caption the image and store alongside its ID for retrieval."""
    caption = await vision.caption(img.data)   # e.g. GPT-4o / BLIP-2
    await db.upsert_chunk(
        chunk_id=f"img:{img.id}",
        content=caption,
        metadata={"image_id": img.id},
    )


@agent.tool
async def search(query: str, k: int = 6) -> list[dict]:
    q_emb = await embedder.embed_query(query)
    return await db.match_chunks(q_emb, k)


async def run(question: str) -> str:
    hits = await search(question, k=6)
    image_ids = [h["metadata"]["image_id"] for h in hits if "image_id" in h.get("metadata", {})]
    # mm_llm accepts both text hits (captions) and raw image references
    return await mm_llm.answer_with_images(question, hits, image_ids)
