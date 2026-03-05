import re
from typing import List, Dict, Any, Set
from pydantic import BaseModel, Field
import logging

# Import the graph database from Phase 4 and ontology from Phase 1
from graph_db import Layer10MemoryGraph
from ontology import Evidence

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# 1. Context Pack Schemas
# -----------------------------------------------------------------------

class RankedEvidence(BaseModel):
    """Represents a single piece of grounded evidence scored against the query."""
    score: float = Field(..., description="Relevance score (mocked for this implementation).")
    claim_id: str = Field(...)
    subject_name: str = Field(...)
    predicate: str = Field(...)
    object_name: str = Field(...)
    excerpt: str = Field(..., description="The exact verbatim text extracted.")
    source_id: str = Field(..., description="The ID of the source document.")
    url: str | None = Field(None)

class ContextPack(BaseModel):
    """The final payload returned to the LLM answering the question."""
    question: str
    matched_entities: List[str]
    ranked_evidence: List[RankedEvidence]

# -----------------------------------------------------------------------
# 2. The Retrieval Engine
# -----------------------------------------------------------------------

class GraphRetriever:
    def __init__(self, memory_store: Layer10MemoryGraph):
        self.memory_store = memory_store

    def _extract_keywords(self, text: str) -> Set[str]:
        """Simple keyword tokenizer. In production, use embeddings or SpaCy/NLTK."""
        words = re.findall(r'\b\w{3,}\b', text.lower())
        stop_words = {"who", "what", "where", "when", "why", "how", "the", "and", "is", "to", "in", "on", "for"}
        return set(words) - stop_words

    def query(self, user_question: str) -> ContextPack:
        """
        Maps a question to candidate entities, traverses the graph for active claims, 
        and ranks the supporting evidence.
        """
        logger.info(f"Processing query: '{user_question}'")
        keywords = self._extract_keywords(user_question)
        
        # 1. Entity Mapping: Find nodes that match our question keywords
        active_graph = self.memory_store.get_active_subgraph()
        matched_entity_ids = set()
        
        for node_id, data in active_graph.nodes(data=True):
            # Check canonical name
            node_name = str(data.get("name", "")).lower()
            if any(kw in node_name for kw in keywords):
                matched_entity_ids.add(node_id)
                continue
                
            # Check aliases
            aliases = data.get("aliases", [])
            if any(kw in str(alias).lower() for alias in aliases for kw in keywords):
                matched_entity_ids.add(node_id)

        # 2. Subgraph Traversal: Gather claims connected to matched entities
        candidate_edges = []
        for entity_id in matched_entity_ids:
            # Get outgoing claims
            for u, v, k, data in active_graph.out_edges(entity_id, keys=True, data=True):
                candidate_edges.append((u, v, k, data))
            # Get incoming claims
            for u, v, k, data in active_graph.in_edges(entity_id, keys=True, data=True):
                candidate_edges.append((u, v, k, data))

        # 3. Evidence Unrolling & Ranking
        # A single claim might have 10 pieces of evidence. We unroll them so the LLM
        # sees the specific excerpts.
        ranked_results = []
        seen_evidence = set() # Prevent duplicate evidence if multiple entities hit the same edge
        
        for u, v, k, data in candidate_edges:
            subject_name = active_graph.nodes[u].get("name", u)
            object_name = active_graph.nodes[v].get("name", v)
            predicate = data.get("predicate", "RELATED_TO")
            
            for ev_dict in data.get("evidence", []):
                # Hash the excerpt + source to ensure uniqueness in our results
                ev_hash = f"{ev_dict['source_id']}|{ev_dict['excerpt']}"
                if ev_hash in seen_evidence:
                    continue
                seen_evidence.add(ev_hash)
                
                # Mock Scoring: In production, calculate cosine similarity between 
                # the user_question embedding and the ev_dict['excerpt'] embedding.
                # Here, we boost the score if the excerpt contains query keywords.
                excerpt_lower = ev_dict['excerpt'].lower()
                keyword_hits = sum(1 for kw in keywords if kw in excerpt_lower)
                mock_score = 0.5 + (keyword_hits * 0.1)
                
                ranked_results.append(
                    RankedEvidence(
                        score=mock_score,
                        claim_id=k,
                        subject_name=subject_name,
                        predicate=predicate,
                        object_name=object_name,
                        excerpt=ev_dict['excerpt'],
                        source_id=ev_dict['source_id'],
                        url=ev_dict.get('url')
                    )
                )

        # Sort by score descending and take top K
        ranked_results.sort(key=lambda x: x.score, reverse=True)
        top_k_results = ranked_results[:5]

        return ContextPack(
            question=user_question,
            matched_entities=list(matched_entity_ids),
            ranked_evidence=top_k_results
        )

# -----------------------------------------------------------------------
# 3. Citation Formatter
# -----------------------------------------------------------------------

def format_context_for_llm(context_pack: ContextPack) -> str:
    """
    Transforms the structured ContextPack into a readable string with strict 
    inline citations for the final answering LLM.
    """
    if not context_pack.ranked_evidence:
        return f"Question: {context_pack.question}\n\nNo relevant context found in the memory graph."

    output = [f"### Context for Question: \"{context_pack.question}\"\n"]
    output.append("The following facts have been retrieved from the organizational memory graph. "
                  "Always cite the provided [Source ID] when answering.\n")
    
    for i, evidence in enumerate(context_pack.ranked_evidence, 1):
        # Format the claim relationship conceptually
        relation = f"{evidence.subject_name} --[{evidence.predicate}]--> {evidence.object_name}"
        
        # Build the strictly grounded text block
        block = (
            f"{i}. Fact: {relation}\n"
            f"   Evidence: \"{evidence.excerpt}\" [{evidence.source_id}]\n"
        )
        output.append(block)

    return "\n".join(output)