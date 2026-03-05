from typing import Dict, List, Optional
from datetime import datetime
import logging

# Assuming Entity, Claim, and Evidence are imported from our Phase 1 ontology.py
from ontology import Entity, Claim, Evidence

logger = logging.getLogger(__name__)

class MemoryGraphStore:
    """
    In-memory representation of the grounded graph. 
    In a production Layer10 environment, this logic would wrap a transactional 
    graph database like Neo4j or a relational store like Postgres.
    """
    def __init__(self):
        self.entities: Dict[str, Entity] = {}
        self.claims: Dict[str, Claim] = {}
        
        # O(1) Lookup Maps
        self.alias_to_canonical: Dict[str, str] = {}
        self.active_conflict_keys: Dict[str, str] = {} # subject_id|predicate -> claim_id
        
        # Append-only ledger to guarantee reversibility
        self.merge_ledger: List[Dict] = []

    # ---------------------------------------------------------
    # 1. Entity Canonicalization
    # ---------------------------------------------------------
    def register_or_merge_entity(self, new_entity: Entity) -> str:
        """
        Resolves entity aliases. Returns the canonical entity_id.
        """
        # Check if the primary ID is already an alias for something else
        if new_entity.entity_id in self.alias_to_canonical:
            return self.alias_to_canonical[new_entity.entity_id]

        # Check if this is a brand new entity
        if new_entity.entity_id not in self.entities:
            self.entities[new_entity.entity_id] = new_entity
            self.alias_to_canonical[new_entity.entity_id] = new_entity.entity_id
            
            # Map all known aliases to this canonical ID
            for alias in new_entity.aliases:
                self.alias_to_canonical[alias] = new_entity.entity_id
                
            return new_entity.entity_id

        # If it exists, merge aliases
        canonical_entity = self.entities[new_entity.entity_id]
        new_aliases = set(new_entity.aliases) - set(canonical_entity.aliases)
        
        if new_aliases:
            canonical_entity.aliases.extend(list(new_aliases))
            for alias in new_aliases:
                self.alias_to_canonical[alias] = canonical_entity.entity_id
            
            # Record merge for reversibility
            self.merge_ledger.append({
                "action": "ADD_ALIASES",
                "target_id": canonical_entity.entity_id,
                "added_aliases": list(new_aliases),
                "timestamp": datetime.now()
            })

        return canonical_entity.entity_id

    # ---------------------------------------------------------
    # 2 & 3. Claim Deduplication & Conflict Handling
    # ---------------------------------------------------------
    def ingest_claim(self, claim: Claim):
        """
        Idempotent claim ingestion. Handles deduplication and temporal conflicts.
        """
        # Step A: Ensure subject and object IDs are canonicalized before hashing
        claim.subject_id = self.alias_to_canonical.get(claim.subject_id, claim.subject_id)
        if claim.object_id:
            claim.object_id = self.alias_to_canonical.get(claim.object_id, claim.object_id)
            
        # Recompute deterministic hash with canonical IDs
        canonical_claim_id = Claim.generate_claim_id(
            claim.subject_id, claim.predicate, claim.object_id or "", claim.object_value or ""
        )
        claim.claim_id = canonical_claim_id

        # EXACT DUPLICATE: We already know this exact fact. Just append evidence.
        if canonical_claim_id in self.claims:
            existing_claim = self.claims[canonical_claim_id]
            
            # Filter out evidence we've already seen (artifact deduplication)
            existing_source_ids = {e.source_id for e in existing_claim.evidence}
            new_evidence = [e for e in claim.evidence if e.source_id not in existing_source_ids]
            
            if new_evidence:
                existing_claim.evidence.extend(new_evidence)
                # Ensure valid_from is the earliest evidence timestamp
                earliest_new = min(e.timestamp for e in new_evidence)
                if earliest_new < existing_claim.valid_from:
                    existing_claim.valid_from = earliest_new
                
                self.merge_ledger.append({
                    "action": "APPEND_EVIDENCE",
                    "claim_id": canonical_claim_id,
                    "evidence_sources": [e.source_id for e in new_evidence],
                    "timestamp": datetime.now()
                })
            return

        # STATE CONFLICT CHECK: Does this invalidate a previous state?
        # e.g., Subject: Ticket_123, Predicate: STATUS. 
        conflict_key = f"{claim.subject_id}|{claim.predicate}"
        
        if conflict_key in self.active_conflict_keys:
            previous_claim_id = self.active_conflict_keys[conflict_key]
            previous_claim = self.claims[previous_claim_id]
            
            # If the new claim is chronologically newer, supersede the old one
            if claim.valid_from > previous_claim.valid_from:
                previous_claim.is_active = False
                previous_claim.valid_until = claim.valid_from
                
                self.merge_ledger.append({
                    "action": "SUPERSEDE_CLAIM",
                    "old_claim_id": previous_claim_id,
                    "new_claim_id": canonical_claim_id,
                    "timestamp": datetime.now()
                })
            else:
                # The incoming claim is historical and doesn't change current active state
                claim.is_active = False
                claim.valid_until = previous_claim.valid_from

        # Finally, store the new claim
        self.claims[canonical_claim_id] = claim
        if claim.is_active:
            self.active_conflict_keys[conflict_key] = canonical_claim_id

    # ---------------------------------------------------------
    # 4. Reversibility Logic (Conceptual Audit)
    # ---------------------------------------------------------
    def rollback_last_merge(self):
        """
        Because we strictly append evidence and never destructively overwrite strings,
        reversing a merge is simply popping the last action from the ledger and undoing it.
        """
        if not self.merge_ledger:
            return
            
        last_action = self.merge_ledger.pop()
        
        if last_action["action"] == "APPEND_EVIDENCE":
            # Reverse: Remove the specific evidence objects from the claim's list
            claim = self.claims[last_action["claim_id"]]
            claim.evidence = [e for e in claim.evidence if e.source_id not in last_action["evidence_sources"]]
            
        elif last_action["action"] == "SUPERSEDE_CLAIM":
            # Reverse: Reactivate the old claim, drop the new one's active status
            old_claim = self.claims[last_action["old_claim_id"]]
            old_claim.is_active = True
            old_claim.valid_until = None
            
            # Restore conflict key routing
            conflict_key = f"{old_claim.subject_id}|{old_claim.predicate}"
            self.active_conflict_keys[conflict_key] = old_claim.claim_id
            
        logger.info(f"Reversed action: {last_action['action']}")