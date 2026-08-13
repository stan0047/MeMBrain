from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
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


@dataclass
class BlastRadiusReport:
    """Lifecycle-aware counterfactual blast radius for a belief lineage.

    Answers: "If belief B1 changed, which decisions across B1's full
    supersession lineage would be affected?"

    The report is strictly read-only. It never transfers B1's dependencies
    onto its superseding generations, never invalidates decisions, and never
    executes actions.

    Attributes:
        belief_id: The queried belief (may be historical/revised or active).
        belief_status: Current status of the queried belief ('active' or
            'revised'), or None if the belief does not exist.
        superseding_generations: Full lineage of generations that supersede
            the queried belief (B2, B3, ...), deterministically ordered by
            created_at (stable tie-breaker on belief_id). Empty for an active
            belief with no superseders. Never a single canonical generation.
        dependents: Decisions affected across the queried belief and all of
            its superseding generations. Each entry carries its own
            relevant_belief_id, so B1's dependents are tagged with B1 and a
            superseding generation's dependents are tagged with that
            generation — dependencies are never merged or reattached.
    """
    belief_id: UUID
    belief_status: Optional[str] = None
    superseding_generations: List[BeliefGeneration] = field(default_factory=list)
    dependents: List[BlastRadiusResult] = field(default_factory=list)