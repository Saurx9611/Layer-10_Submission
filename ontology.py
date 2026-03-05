from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Literal
from datetime import datetime
import hashlib

class Evidence(BaseModel):
    """
    The immutable foundation of the memory graph. Every claim MUST be backed by this.
    """
    source_id: str = Field(..., description="Unique ID of the source artifact (e.g., 'issue_123_comment_456').")
    excerpt: str = Field(..., description="Exact verbatim string extracted from the text.")
    start_offset: int = Field(..., description="Character start index of the excerpt in the source text.")
    end_offset: int = Field(..., description="Character end index of the excerpt in the source text.")
    timestamp: datetime = Field(..., description="The time the statement was made in the source.")
    url: Optional[str] = Field(None, description="A direct link to the source if available.")

    @field_validator('end_offset')
    def offsets_must_be_valid(cls, v, info):
        if 'start_offset' in info.data and v <= info.data['start_offset']:
            raise ValueError("end_offset must be strictly greater than start_offset")
        return v

class Entity(BaseModel):
    """
    Canonical representation of a person, component, or artifact.
    """
    entity_id: str = Field(..., description="Deterministic ID (e.g., 'user:saurx9611' or 'component:dataframe').")
    entity_type: Literal["Person", "Component", "Ticket", "Project", "Organization"] = Field(...)
    name: str = Field(..., description="Primary canonical display name.")
    aliases: List[str] = Field(default_factory=list, description="Alternative names or handles for deduplication.")

class Claim(BaseModel):
    """
    A factual statement or relationship extracted from the text.
    Designed to hold multiple pieces of evidence over time.
    """
    claim_id: str = Field(..., description="Deterministic hash of subject + predicate + object for deduping.")
    subject_id: str = Field(..., description="Entity ID of the subject.")
    predicate: str = Field(..., description="Relationship type (e.g., 'REPORTED_BUG', 'ASSIGNED_TO', 'DEPENDS_ON').")
    
    # A claim can relate to another entity OR be a property value (e.g., status = "CLOSED")
    object_id: Optional[str] = Field(None, description="Entity ID of the object, if this is a relational claim.")
    object_value: Optional[str] = Field(None, description="String value, if this is a property claim.")
    
    evidence: List[Evidence] = Field(..., min_length=1, description="Mandatory list of supporting evidence.")
    
    # Temporal fields to handle revisions and "current vs historical" state
    valid_from: datetime = Field(..., description="Timestamp of the earliest piece of evidence.")
    valid_until: Optional[datetime] = Field(None, description="Timestamp when this claim was reversed/invalidated.")
    is_active: bool = Field(True, description="True if this claim represents the current organizational truth.")

    @field_validator('object_value')
    def must_have_object_or_value(cls, v, info):
        if not v and not info.data.get('object_id'):
            raise ValueError("A claim must have either an object_id or an object_value.")
        return v

    @classmethod
    def generate_claim_id(cls, subject_id: str, predicate: str, object_id: str = "", object_value: str = "") -> str:
        """Utility to generate a deterministic hash for identical claims to merge natively."""
        base_string = f"{subject_id}|{predicate}|{object_id}|{object_value}".lower()
        return hashlib.sha256(base_string.encode()).hexdigest()