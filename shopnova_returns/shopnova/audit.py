"""
Audit log. Append-only. In production this writes to BigQuery with 5-year
retention. Here it's an in-memory list for inspection.

The contract: every state transition writes an audit row before the action
that follows. If the action fails, the audit row records the attempt; the
next row records the failure. No state change ever happens un-audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID

from .state import ReturnState


@dataclass
class AuditRow:
    timestamp: datetime
    return_id: UUID
    from_state: ReturnState
    to_state: ReturnState
    actor: str
    note: str
    cost_delta_inr: Decimal
    workflow_version: str
    policy_version: str
    extras: dict[str, Any] = field(default_factory=dict)


class AuditLog:
    """In-memory audit log. Thread-safety not modeled (single-process prototype)."""

    def __init__(self) -> None:
        self._rows: list[AuditRow] = []

    def write(
        self,
        return_id: UUID,
        from_state: ReturnState,
        to_state: ReturnState,
        actor: str,
        note: str = "",
        cost_delta_inr: Decimal = Decimal("0"),
        workflow_version: str = "v1.0.0",
        policy_version: str = "v1.0.0",
        **extras: Any,
    ) -> None:
        row = AuditRow(
            timestamp=datetime.now(timezone.utc),
            return_id=return_id,
            from_state=from_state,
            to_state=to_state,
            actor=actor,
            note=note,
            cost_delta_inr=cost_delta_inr,
            workflow_version=workflow_version,
            policy_version=policy_version,
            extras=extras,
        )
        self._rows.append(row)

    def rows_for(self, return_id: UUID) -> list[AuditRow]:
        return [r for r in self._rows if r.return_id == return_id]

    def all_rows(self) -> list[AuditRow]:
        return list(self._rows)

    def __len__(self) -> int:
        return len(self._rows)


# Single process-wide instance for the prototype.
audit_log = AuditLog()
