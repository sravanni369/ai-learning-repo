# 🤖 AI Learning Repository

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![RAG Techniques](https://img.shields.io/badge/RAG_Techniques-34-green.svg)](#rag-techniques)
[![AI Agents](https://img.shields.io/badge/AI_Agent_Patterns-5-orange.svg)](#ai-agent-building)
[![Multi-Agent](https://img.shields.io/badge/Multi_Agent_Patterns-6-purple.svg)](#multi-agent-systems)

> **A comprehensive collection of AI implementation patterns** covering RAG techniques, AI agent building, and multi-agent systems — distilled from leading AI research and practical guides.

---

## 📚 Source Materials

| # | Document | Author(s) | Focus |
|---|----------|-----------|-------|
| 1 | *34 RAG Techniques* | Lamhot Siagian | Retrieval-Augmented Generation patterns |
| 2 | *Building AI Agents* | Day 29 — Agentic AI Series | Agent design & deployment |
| 3 | *Building Applications with AI Agents* | Michael Albada (O'Reilly, 2025) | Multi-agent architectures |
| 4 | *AI for Qualitative Research* | Garcia Quevedo & Kuri (Palgrave, 2026) | API integration patterns |

---

## 🗂 Repository Structure

```
ai-learning-repo/
├── README.md
├── requirements.txt
├── ai_agent/                          # From "Building AI Agents"
│   ├── 01_problem_selection.py        # Identify good agent problems
│   ├── 02_no_code_tools.py            # No-code / low-code agent tools
│   ├── 03_five_step_builder.py        # 5-step agent builder pattern
│   ├── 04_common_mistakes.py          # Pitfalls & monitoring
│   └── 05_api_integrations.py         # OpenAI / HF / Groq / Gemini clients
│
├── multi_agents/                      # From "Building Applications with AI Agents"
│   ├── 01_agent_types.py              # Reflex → Deep Research taxonomy
│   ├── 02_tool_use.py                 # Tool registries & selection strategies
│   ├── 03_coordination_patterns.py    # Democratic, hierarchical, swarm, A2A
│   ├── 04_memory_and_knowledge.py     # Context window, vector memory, KG
│   ├── 05_validation_monitoring.py    # Eval, tracing, shadow/canary deploys
│   └── 06_security_and_collaboration.py # Prompt injection, safeguards, HITL
│
└── rag_techniques/                    # From "34 RAG Techniques"
    ├── 01_agentic_rag.py              # Agentic RAG with Contextual AI
    ├── 02_basic_rag.py                # Basic RAG
    ├── 03_rag_csv.py                  # RAG with CSV Files
    ├── 04_reliable_rag.py             # Reliable RAG
    ├── 05_chunk_size_tuning.py        # Optimizing Chunk Sizes
    ├── 06_proposition_chunking.py     # Proposition Chunking
    ├── 07_query_transformations.py    # Query Transformations
    ├── 08_hyde.py                     # HyDE
    ├── 09_hype.py                     # HyPE
    ├── 10_contextual_chunk_headers.py # Contextual Chunk Headers
    ├── 11_relevant_segment_extraction.py # Relevant Segment Extraction
    ├── 12_context_window_enhancement.py  # Context Window Enhancement
    ├── 13_semantic_chunking.py        # Semantic Chunking
    ├── 14_contextual_compression.py   # Contextual Compression
    ├── 15_document_augmentation.py    # Document Augmentation
    ├── 16_fusion_retrieval.py         # Fusion Retrieval
    ├── 17_reranking.py                # Reranking
    ├── 18_multifaceted_filtering.py   # Multi-faceted Filtering
    ├── 19_hierarchical_indices.py     # Hierarchical Indices
    ├── 20_ensemble_retrieval.py       # Ensemble Retrieval
    ├── 21_dartboard_retrieval.py      # Dartboard Retrieval (MMR)
    ├── 22_multimodal_rag.py           # Multi-modal RAG
    ├── 23_retrieval_feedback_loop.py  # Retrieval with Feedback Loop
    ├── 24_adaptive_retrieval.py       # Adaptive Retrieval
    ├── 25_iterative_retrieval.py      # Iterative Retrieval
    ├── 26_deepeval.py                 # DeepEval
    ├── 27_grouse.py                   # GroUSE
    ├── 28_explainable_retrieval.py    # Explainable Retrieval
    ├── 29_graph_rag.py                # Graph RAG
    ├── 30_microsoft_graphrag.py       # Microsoft GraphRAG
    ├── 31_raptor.py                   # RAPTOR
    ├── 32_self_rag.py                 # Self-RAG
    ├── 33_corrective_rag.py           # Corrective RAG (CRAG)
    └── 34_sophisticated_controllable_agent.py # Sophisticated Controllable Agent
```

---

## 📋 Quick Reference

### RAG Techniques

| # | Technique | Category | Key Feature |
|---|-----------|----------|-------------|
| 01 | Agentic RAG | Key Collaboration | Tool-using agent + grounded generation |
| 02 | Basic RAG | Foundational | Top-k retrieval + prompt augmentation |
| 03 | RAG with CSV | Foundational | Row-wise indexing + metadata filters |
| 04 | Reliable RAG | Foundational | Validation loop (relevance + grounding) |
| 05 | Chunk Size Tuning | Foundational | Chunk/overlap tuning with offline eval |
| 06 | Proposition Chunking | Foundational | LLM-assisted proposition extraction |
| 07 | Query Transformations | Query Enhancement | Query rewriting + decomposition |
| 08 | HyDE | Query Enhancement | Synthetic document embedding |
| 09 | HyPE | Query Enhancement | Prompt-style query expansion |
| 10 | Contextual Chunk Headers | Context Enrichment | Document/section context prefixes |
| 11 | Relevant Segment Extraction | Context Enrichment | Span-level extraction after retrieval |
| 12 | Context Window Enhancement | Context Enrichment | Neighbor chunk expansion |
| 13 | Semantic Chunking | Context Enrichment | Boundary-aware chunking |
| 14 | Contextual Compression | Context Enrichment | Query-aware compression |
| 15 | Document Augmentation | Context Enrichment | Synthetic question augmentation |
| 16 | Fusion Retrieval | Advanced Retrieval | Dense + BM25 fusion via RRF |
| 17 | Reranking | Advanced Retrieval | Cross-encoder second-stage reranking |
| 18 | Multi-faceted Filtering | Advanced Retrieval | Metadata-aware retrieval (ACL/tenant) |
| 19 | Hierarchical Indices | Advanced Retrieval | Coarse→fine retrieval |
| 20 | Ensemble Retrieval | Advanced Retrieval | Merge dense/sparse/domain retrievers |
| 21 | Dartboard Retrieval | Advanced Retrieval | MMR-based diversified retrieval |
| 22 | Multi-modal RAG | Advanced Retrieval | Caption/vision embeddings + text |
| 23 | Feedback Loop | Iterative | Online learning from user feedback |
| 24 | Adaptive Retrieval | Iterative | Route queries by intent/domain |
| 25 | Iterative Retrieval | Iterative | Multi-round retrieve→analyze loop |
| 26 | DeepEval | Evaluation | Automated RAG testing harness |
| 27 | GroUSE | Evaluation | Grounded generation evaluation |
| 28 | Explainable Retrieval | Explainability | Attribution + transparency |
| 29 | Graph RAG | Advanced Architecture | Graph traversal + vector search |
| 30 | Microsoft GraphRAG | Advanced Architecture | Community summaries + local retrieval |
| 31 | RAPTOR | Advanced Architecture | Recursive summarization tree |
| 32 | Self-RAG | Advanced Architecture | Self-critique + retrieval decision |
| 33 | Corrective RAG | Advanced Architecture | Corrective retrieval + fallback |
| 34 | Controllable Agent | Special Technique | Deterministic control graph + verification |

### AI Agent Building

| # | Pattern | Key Concept |
|---|---------|-------------|
| 01 | Problem Selection | Identify tasks suitable for AI agents |
| 02 | No-Code Tools | Zapier, Make, LangFlow, FlowiseAI |
| 03 | Five-Step Builder | System prompt → test → human review → graduate |
| 04 | Common Mistakes | Complexity validation, monitoring, edge cases |
| 05 | API Integrations | OpenAI, HuggingFace, Groq, Gemini clients |

### Multi-Agent Systems

| # | Pattern | Key Concept |
|---|---------|-------------|
| 01 | Agent Types | Reflex → ReAct → Planner → Deep Research |
| 02 | Tool Use | Registry, semantic selection, MCP |
| 03 | Coordination | Democratic, hierarchical, swarm, A2A |
| 04 | Memory & Knowledge | Context window, vector store, knowledge graph |
| 05 | Validation & Monitoring | Eval, tracing, shadow/canary deploys |
| 06 | Security & Collaboration | Prompt injection guards, HITL, safeguards |

---

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/sravanni369/ai-learning-repo.git
cd ai-learning-repo

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

## 📦 Requirements

Core dependencies include:
- **LLM clients**: `openai`, `anthropic`, `groq`, `google-generativeai`
- **Agent framework**: `pydantic-ai`, `langchain`, `llama-index`
- **Vector stores**: `faiss-cpu`, `chromadb`
- **ML/NLP**: `sentence-transformers`, `scikit-learn`, `numpy`, `pandas`
- **Observability**: `opentelemetry-sdk`

See [requirements.txt](requirements.txt) for the full list.

---

## 🎯 Learning Paths

### Path 1: RAG Fundamentals → Advanced
```
02 Basic RAG → 05 Chunk Sizing → 07 Query Transforms → 08 HyDE
→ 16 Fusion → 17 Reranking → 01 Agentic RAG → 32 Self-RAG
```

### Path 2: Agent Building
```
ai_agent/01 Problem Selection → 02 No-Code Tools → 03 Five-Step Builder
→ 04 Common Mistakes → 05 API Integrations
```

### Path 3: Multi-Agent Systems
```
multi_agents/01 Agent Types → 02 Tool Use → 03 Coordination
→ 04 Memory → 05 Validation → 06 Security
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-technique`)
3. Commit your changes (`git commit -m 'Add new RAG technique'`)
4. Push to the branch (`git push origin feature/new-technique`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## 🙏 Credits

- **Lamhot Siagian** — 34 RAG Techniques
- **Agentic AI Series** — Building AI Agents
- **Michael Albada** (O'Reilly) — Building Applications with AI Agents
- **Garcia Quevedo & Kuri** (Palgrave) — AI for Qualitative Research
