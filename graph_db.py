import networkx as nx
from typing import List, Dict, Any, Optional
import logging

# Import the core ontology from Phase 1
from ontology import Entity, Claim, Evidence

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Layer10MemoryGraph:
    """
    Physical graph storage using NetworkX MultiDiGraph.
    Core objects include entities as nodes, and claims/relations as edges with evidence pointers[cite: 60].
    """
    def __init__(self):
        # MultiDiGraph is crucial: it allows multiple distinct claims (edges) 
        # to exist between the same subject and object nodes.
        self.G = nx.MultiDiGraph()

    # ---------------------------------------------------------
    # 1. Node (Entity) Management
    # ---------------------------------------------------------
    def upsert_entity(self, entity: Entity) -> None:
        """
        Safely injects or updates a Node in the graph.
        """
        if self.G.has_node(entity.entity_id):
            # Update existing node attributes
            nx.set_node_attributes(self.G, {
                entity.entity_id: {
                    "name": entity.name,
                    "entity_type": entity.entity_type,
                    "aliases": entity.aliases
                }
            })
            logger.debug(f"Updated node: {entity.entity_id}")
        else:
            # Insert brand new node
            self.G.add_node(
                entity.entity_id,
                name=entity.name,
                entity_type=entity.entity_type,
                aliases=entity.aliases
            )
            logger.debug(f"Inserted node: {entity.entity_id}")

    # ---------------------------------------------------------
    # 2. Edge (Claim & Evidence) Management
    # ---------------------------------------------------------
    def upsert_claim(self, claim: Claim) -> None:
        """
        Safely injects or updates an Edge (Claim). 
        Evidence objects are strictly serialized and attached to the edge attributes.
        """
        source = claim.subject_id
        
        # Determine the target node based on relational vs. property claims
        if claim.object_id:
            target = claim.object_id
        else:
            # For property claims (e.g., state changing to "CLOSED"), 
            # we create a literal pseudo-node to maintain the edge structure.
            target = f"LITERAL:{claim.object_value}"
            if not self.G.has_node(target):
                self.G.add_node(target, entity_type="Literal", name=claim.object_value)

        # Guardrail: Ensure source/target nodes exist to prevent orphaned edges
        if not self.G.has_node(source):
            logger.warning(f"Source node {source} missing. Creating placeholder.")
            self.G.add_node(source, entity_type="Unknown", name=source)
        if not self.G.has_node(target):
            logger.warning(f"Target node {target} missing. Creating placeholder.")
            self.G.add_node(target, entity_type="Unknown", name=target)

        # In a NetworkX MultiDiGraph, the 'key' parameter uniquely identifies 
        # a specific edge between two nodes. We use our deterministic claim_id.
        if self.G.has_edge(source, target, key=claim.claim_id):
            # Update existing edge: This happens when Phase 3 merges new evidence 
            # into an existing claim, or alters the 'is_active' state.
            edge_data = self.G[source][target][claim.claim_id]
            
            # Serialize Pydantic Evidence models to standard dicts for NetworkX storage
            edge_data["evidence"] = [e.model_dump() for e in claim.evidence]
            edge_data["is_active"] = claim.is_active
            edge_data["valid_until"] = claim.valid_until
            
            logger.debug(f"Updated edge (claim): {claim.claim_id}")
        else:
            # Insert entirely new edge
            self.G.add_edge(
                source,
                target,
                key=claim.claim_id,
                predicate=claim.predicate,
                evidence=[e.model_dump() for e in claim.evidence],
                valid_from=claim.valid_from,
                valid_until=claim.valid_until,
                is_active=claim.is_active
            )
            logger.debug(f"Inserted edge (claim): {claim.claim_id}")

    # ---------------------------------------------------------
    # 3. Graph Query Utilities
    # ---------------------------------------------------------
    def get_active_subgraph(self) -> nx.MultiDiGraph:
        """
        Returns a filtered view of the graph containing ONLY currently active claims.
        This explicitly addresses the 'historical' vs 'current' requirement.
        """
        def filter_active_edges(u, v, k):
            # Read the 'is_active' attribute from the edge
            return self.G[u][v][k].get("is_active", False)
            
        return nx.subgraph_view(self.G, filter_edge=filter_active_edges)

    def get_node_context(self, entity_id: str) -> Dict[str, Any]:
        """
        Retrieves a 1-hop neighborhood for a specific entity.
        Useful for building the context packs for the LLM during retrieval.
        """
        if not self.G.has_node(entity_id):
            return {}
            
        node_data = self.G.nodes[entity_id]
        edges_out = self.G.out_edges(entity_id, keys=True, data=True)
        edges_in = self.G.in_edges(entity_id, keys=True, data=True)
        
        return {
            "entity": node_data,
            "outgoing_claims": [data for _, _, _, data in edges_out],
            "incoming_claims": [data for _, _, _, data in edges_in]
        }