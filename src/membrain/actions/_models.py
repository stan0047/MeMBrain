from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from uuid import UUID


@dataclass
class Action:
    id: UUID
    decision_id: UUID
    status: str
    execution_ref: Optional[str] = None
    executed_at: Optional[str] = None
    created_at: str = ""
    updated_at: Optional[str] = None
