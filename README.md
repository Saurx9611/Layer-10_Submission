# Layer10 Memory Graph: Grounded Organizational Memory 🧠

This repository contains a production-ready prototype designed to transform scattered organizational knowledge (emails, chat, docs, tickets) into a queryable, grounded long-term memory graph. Built to prioritize correctness over time, this system handles the messy reality of human communication: edits, state changes, decision reversals, and conflicting information.

## 🎯 Core Engineering Philosophy

A memory system fails if it stores the same thing 100 different ways, or if it hallucinates facts. This architecture is built on three pillars:

* **Strict Evidence Grounding:** No claim enters the graph without an exact, mathematically verified substring excerpt from a source document.
* **Deterministic Deduplication:** `O(1)` claim merging via cryptographic hashing prevents graph bloat.
* **Immutable History:** The graph is an append-only event log. Reversals and state changes supersede older claims without deleting the historical audit trail.

## 🏗️ System Architecture

The pipeline processes unstructured data through a strict lifecycle:

### 1. Ingestion (`ingest_github.py`)
Fetches structured metadata and unstructured discussion threads from the public `pandas-dev/pandas` GitHub repository, simulating a high-velocity, real-world corpus.

### 2. Structured Extraction & Quality Gates (`extractor.py`)
Utilizes the `instructor` library to enforce a strict Pydantic ontology.
* **Self-Healing Loop:** The LLM is forced to provide exact, verbatim text excerpts. If the excerpt is not a mathematical substring of the source text, a Python `ValueError` triggers an automatic LLM retry to fix the hallucination.

### 3. Canonicalization & Deduplication (`memory_store.py`)
* **Entity Canonicalization:** A hash map dynamically resolves aliases, renames, and collisions to a single canonical node.
* **Claim Deduplication:** Claims are deterministically hashed via `subject|predicate|object`. Repeated statements of the same fact append new `Evidence` objects to the existing claim rather than duplicating the edge.

### 4. Graph Storage (`graph_db.py`)
A physical NetworkX MultiDiGraph separating Entities (Nodes) and Claims (Edges). `Evidence` objects are strictly serialized and attached directly to the edges to ensure zero-latency provenance lookups.

### 5. Grounded Retrieval API (`retriever.py`)
Maps natural language questions to graph traversal paths, returning a grounded `ContextPack`. Every returned item includes strictly formatted citations pointing to exact source IDs.

### 6. Interactive Visualization (`app.py`)
A Streamlit + Pyvis web application allowing users to navigate the entity graph and audit the exact source excerpts supporting any given claim via an interactive Evidence Panel.


## 🚀 Quickstart & Reproducibility

Run the pipeline end-to-end locally:

### 1. Environment Setup

uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install pydantic requests instructor openai networkx streamlit pyvis

### 2. Set API Keys
export OPENAI_API_KEY="your-api-key-here"

### 3. Launch the Explorer UI
uv run streamlit run app.py

Navigate to http://localhost:8501 to explore the network nodes and verify claim provenance.

## 🏢 Layer10 Target Environment Considerations

Adapting this prototype for an enterprise deployment across email, Slack/Teams, and structured systems like Jira/Linear requires specific operational shifts:

* **Unstructured + Structured Fusion:** Jira/Linear entities are ingested first as canonical anchors. The extraction pipeline is then prompted to aggressively resolve unstructured Slack/Email chatter back to these deterministic nodes.
* **Durable Memory vs. Ephemeral Context:** To prevent graph bloat, we strictly filter out casual chatter and rely on `is_active` edge properties to deprecate outdated information naturally without deleting history.
* **Permissions & Safety:** Memory retrieval is constrained by access to underlying sources. Every `Evidence` object inherits the Access Control List (ACL) of its origin document. During retrieval, the active subgraph is dynamically pruned based on the querying user's authentication token.
* **Operational Scaling:** A lightweight, fine-tuned router model should filter incoming streams, passing only high-signal text to the full extraction pipeline via an event-driven architecture (e.g., Kafka) to manage costs.

## 👨‍💻 Author

**Saurav Shekhar** * **GitHub:** [@Saurx9611](https://github.com/Saurx9611)
