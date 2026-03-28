"""
AI for Qualitative Research — Chapter 5: API Integrations
Source: AI for Qualitative Research (Garcia Quevedo & Kuri, Palgrave 2026)

Covers: OpenAI, HuggingFace, Groq, and Google Gemini API patterns
        for text exploration, summarisation, classification, and clustering.
"""

import os
from dataclasses import dataclass
from typing import Any


# — 1. OpenAI API —————————————————————————————————————————
class OpenAIClient:
    """Thin wrapper around the openai SDK for research tasks."""

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini"):
        import openai
        self.client = openai.OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        self.model = model

    def complete(self, prompt: str, system: str = "", max_tokens: int = 1024) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    def embed(self, texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
        response = self.client.embeddings.create(input=texts, model=model)
        return [item.embedding for item in response.data]


# — 2. HuggingFace Inference API ——————————————————————————————
class HuggingFaceClient:
    """
    Call HuggingFace hosted inference endpoints.
    Useful for open-weight models (Llama, Mistral, Falcon, etc.)
    """

    def __init__(self, api_key: str | None = None):
        from huggingface_hub import InferenceClient
        self.client = InferenceClient(token=api_key or os.environ["HF_API_KEY"])

    def complete(
        self,
        prompt: str,
        model: str = "mistralai/Mistral-7B-Instruct-v0.3",
        max_tokens: int = 512,
    ) -> str:
        result = self.client.text_generation(
            prompt,
            model=model,
            max_new_tokens=max_tokens,
        )
        return result

    def classify(self, text: str, labels: list[str]) -> dict:
        """Zero-shot classification via HuggingFace pipeline."""
        result = self.client.zero_shot_classification(
            text,
            candidate_labels=labels,
        )
        return dict(zip(result["labels"], result["scores"]))


# — 3. Groq API ———————————————————————————————————————————
class GroqClient:
    """
    Groq provides ultra-fast inference for open-weight models.
    Drop-in replacement for OpenAI-compatible workflows.
    """

    def __init__(self, api_key: str | None = None, model: str = "llama3-8b-8192"):
        from groq import Groq
        self.client = Groq(api_key=api_key or os.environ["GROQ_API_KEY"])
        self.model = model

    def complete(self, prompt: str, system: str = "", max_tokens: int = 1024) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content


# — 4. Google Gemini API ——————————————————————————————————————
class GeminiClient:
    """Google Gemini via the google-generativeai SDK."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-1.5-flash"):
        import google.generativeai as genai
        genai.configure(api_key=api_key or os.environ["GOOGLE_API_KEY"])
        self.model = genai.GenerativeModel(model)

    def complete(self, prompt: str, max_tokens: int = 1024) -> str:
        response = self.model.generate_content(
            prompt,
            generation_config={"max_output_tokens": max_tokens},
        )
        return response.text


# — Qualitative research tasks ————————————————————————————————
@dataclass
class Document:
    id: str
    text: str
    metadata: dict


class QualitativeAnalyser:
    """
    High-level research tasks: summarisation, classification,
    thematic coding, and relevant data selection.
    """

    def __init__(self, llm):
        self.llm = llm

    # — Text exploration & summarisation ——————————————————————
    def summarise(self, doc: Document, focus: str = "") -> str:
        prompt = f"Summarise the following text concisely."
        if focus:
            prompt += f" Focus on aspects related to: {focus}."
        prompt += f"\n\n{doc.text}"
        return self.llm.complete(prompt)

    def extract_themes(self, docs: list[Document], n_themes: int = 5) -> list[str]:
        combined = "\n\n---\n\n".join(d.text[:2000] for d in docs)
        prompt = (
            f"Identify the {n_themes} most prominent themes across these documents.\n"
            "List each theme as a short label followed by a one-sentence description.\n\n"
            f"{combined}"
        )
        raw = self.llm.complete(prompt)
        return [line.strip() for line in raw.split("\n") if line.strip()]

    # — Classification ————————————————————————————————————————
    def classify(self, doc: Document, categories: list[str]) -> str:
        prompt = (
            f"Classify the following text into exactly one category.\n"
            f"Categories: {', '.join(categories)}\n\n"
            f"Text: {doc.text[:1500]}\n\n"
            "Reply with the category name only."
        )
        return self.llm.complete(prompt).strip()

    def classify_batch(self, docs: list[Document], categories: list[str]) -> dict[str, str]:
        return {doc.id: self.classify(doc, categories) for doc in docs}

    # — Relevant data selection ———————————————————————————————
    def is_relevant(self, doc: Document, research_question: str) -> bool:
        prompt = (
            f"Research question: {research_question}\n\n"
            f"Document: {doc.text[:1000]}\n\n"
            "Is this document relevant to the research question? Reply YES or NO."
        )
        answer = self.llm.complete(prompt).strip().upper()
        return answer.startswith("YES")

    def filter_relevant(
        self,
        docs: list[Document],
        research_question: str,
    ) -> list[Document]:
        return [d for d in docs if self.is_relevant(d, research_question)]

    # — Open coding (qualitative coding) ——————————————————————
    def open_code(self, doc: Document, existing_codes: list[str] | None = None) -> list[str]:
        existing = f"Existing codes: {', '.join(existing_codes)}\n" if existing_codes else ""
        prompt = (
            f"{existing}"
            "Apply open qualitative codes to the following text. "
            "Return a JSON array of short code labels.\n\n"
            f"{doc.text[:2000]}"
        )
        import json
        raw = self.llm.complete(prompt)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: extract comma-separated or line-separated values
            return [c.strip().strip('"') for c in raw.replace("[", "").replace("]", "").split(",")]


# — Clustering (semantic) —————————————————————————————————————
class SemanticClusterer:
    """
    Cluster documents by semantic similarity using embeddings + k-means.
    """

    def __init__(self, embedder):
        self.embedder = embedder

    def cluster(self, docs: list[Document], n_clusters: int = 5) -> dict[int, list[str]]:
        from sklearn.cluster import KMeans
        import numpy as np

        texts = [d.text[:512] for d in docs]
        embeddings = self.embedder.embed(texts)
        X = np.array(embeddings)

        km = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        labels = km.fit_predict(X)

        clusters: dict[int, list[str]] = {i: [] for i in range(n_clusters)}
        for doc, label in zip(docs, labels):
            clusters[int(label)].append(doc.id)
        return clusters
