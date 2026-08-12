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