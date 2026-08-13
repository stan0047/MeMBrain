from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from uuid import UUID


@dataclass
class Decision:
    id: UUID
    description: str
    status: str
    created_by_agent: str
    created_at: str = ""


@dataclass
class Dependency:
    belief_id: UUID
    decision_id: UUID
    created_at: str = ""
    dependency_type: str = "depends_on"


@dataclass
class BlastRadiusResult:
    decision_id: UUID
    decision_statement: str
    decision_state: str
    dependency_relationship: str
    relevant_belief_id: UUID
    is_operationally_affected: bool
    is_historically_affected: bool
    is_executed: bool


@dataclass
class BeliefGeneration:
    """A belief generation that supersedes a historical belief.

    Represents the reverse of the stored lineage relationship:
    a row where beliefs.supersedes_belief_id = <historical belief id>.

    A historical belief may have multiple superseding generations
    (technical design §8 / Task 8B). The active generations among these
    are the operationally current carriers of the claim.
    """
    belief_id: UUID
    statement: str
    confidence: float
    status: str
    supersedes_belief_id: UUID
    created_at: str = ""