import instructor
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator, ValidationInfo
from typing import List, Optional, Dict, Any
from datetime import datetime
import logging

# Import the core ontology from Phase 1
from ontology import Entity, Claim, Evidence

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# 1. LLM-Facing Extraction Schemas
# We define a slightly simplified schema for the LLM to generate, 
# which we then map to our rigorous canonical ontology.
# -----------------------------------------------------------------------

class LLMClaimData(BaseModel):
    """Temporary model representing the LLM's raw extraction before grounding validation."""
    subject_id: str = Field(..., description="Entity ID of the subject.")
    predicate: str = Field(..., description="Relationship type (e.g., 'REPORTED_BUG', 'ASSIGNED_TO').")
    object_id: Optional[str] = Field(None, description="Entity ID of the object.")
    object_value: Optional[str] = Field(None, description="String value, if property claim.")
    exact_excerpt: str = Field(..., description="MUST be an EXACT, verbatim substring from the source text.")

    @field_validator('exact_excerpt')
    def excerpt_must_be_verbatim(cls, v: str, info: ValidationInfo):
        """
        QUALITY GATE: Strict Grounding Validation.
        This checks if the LLM hallucinated or paraphrased the excerpt.
        """
        context = info.context
        if context and 'source_text' in context:
            source_text = context['source_text']
            if v not in source_text:
                # This ValueError is caught by 'instructor', which automatically 
                # sends the error back to the LLM and asks it to retry and fix it!
                raise ValueError(
                    f"Validation Failed: The excerpt '{v}' was NOT found verbatim in the source text. "
                    "You must extract exact substrings without modifying punctuation or capitalization."
                )
        return v

class DocumentExtraction(BaseModel):
    """The root schema we ask the LLM to populate."""
    entities: List[Entity] = Field(default_factory=list, description="Entities mentioned in the text.")
    claims: List[LLMClaimData] = Field(default_factory=list, description="Factual claims and relationships.")

# -----------------------------------------------------------------------
# 2. The Extractor Pipeline
# -----------------------------------------------------------------------

class KnowledgeExtractor:
    def __init__(self, model_name: str = "gpt-4o-mini", api_key: str = None):
        """
        Initializes the extractor. We use instructor to patch the standard client.
        You can easily swap this for a local model using litellm proxy.
        """
        # Patching provides the `response_model` parameter and automatic retries
        self.client = instructor.from_openai(OpenAI(api_key=api_key))
        self.model_name = model_name

    def extract_and_ground(
        self, 
        text: str, 
        source_id: str, 
        timestamp: datetime, 
        url: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Main pipeline: Takes raw text, extracts knowledge, enforces strict grounding,
        calculates character offsets, and maps to canonical Phase 1 models.
        """
        logger.info(f"Starting extraction for source: {source_id}")

        try:
            # 1. LLM Extraction with Automatic Validation & Retries
            # We pass the 'source_text' in the validation_context so our Pydantic 
            # validator can verify the verbatim match during the LLM's response generation.
            raw_extraction: DocumentExtraction = self.client.chat.completions.create(
                model=self.model_name,
                response_model=DocumentExtraction,
                max_retries=3, # Quality Gate: Automatically retry partial/invalid outputs up to 3 times
                validation_context={"source_text": text},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert knowledge extraction system. Extract entities and factual claims "
                            "from the provided text. Every claim MUST be supported by an exact verbatim excerpt "
                            "from the text. Do not paraphrase."
                        )
                    },
                    {"role": "user", "content": f"Extract knowledge from this text:\n\n{text}"}
                ]
            )
        except Exception as e:
            logger.error(f"Extraction failed after retries for {source_id}: {e}")
            return {"entities": [], "claims": []}

        # 2. Map to Canonical Ontology & Calculate Offsets
        canonical_claims = []
        for llm_claim in raw_extraction.claims:
            # Because of our Pydantic validator, we are GUARANTEED that exact_excerpt is in text
            start_offset = text.find(llm_claim.exact_excerpt)
            end_offset = start_offset + len(llm_claim.exact_excerpt)

            # Build the Evidence object 
            evidence = Evidence(
                source_id=source_id,
                excerpt=llm_claim.exact_excerpt,
                start_offset=start_offset,
                end_offset=end_offset,
                timestamp=timestamp,
                url=url
            )

            # Generate the deterministic claim ID for future deduplication
            claim_id = Claim.generate_claim_id(
                subject_id=llm_claim.subject_id,
                predicate=llm_claim.predicate,
                object_id=llm_claim.object_id or "",
                object_value=llm_claim.object_value or ""
            )

            # Build the Canonical Claim
            canonical_claim = Claim(
                claim_id=claim_id,
                subject_id=llm_claim.subject_id,
                predicate=llm_claim.predicate,
                object_id=llm_claim.object_id,
                object_value=llm_claim.object_value,
                evidence=[evidence],
                valid_from=timestamp,
                is_active=True
            )
            canonical_claims.append(canonical_claim)

        logger.info(f"Successfully extracted {len(raw_extraction.entities)} entities and {len(canonical_claims)} grounded claims.")
        
        return {
            "entities": raw_extraction.entities,
            "claims": canonical_claims
        }

# -----------------------------------------------------------------------
# Example Usage
# -----------------------------------------------------------------------
if __name__ == "__main__":
    extractor = KnowledgeExtractor()
    
    sample_text = "I've reviewed the issue. @saurx9611 will take ownership of the database migration ticket."
    
    results = extractor.extract_and_ground(
        text=sample_text,
        source_id="issue_456_comment_12",
        timestamp=datetime.now(),
        url="https://github.com/pandas-dev/pandas/issues/456#issuecomment-12"
    )
    
    for claim in results["claims"]:
        print(f"Claim ID: {claim.claim_id}")
        print(f"  {claim.subject_id} -> {claim.predicate} -> {claim.object_id or claim.object_value}")
        print(f"  Evidence: '{claim.evidence[0].excerpt}' (Offsets: {claim.evidence[0].start_offset}-{claim.evidence[0].end_offset})")