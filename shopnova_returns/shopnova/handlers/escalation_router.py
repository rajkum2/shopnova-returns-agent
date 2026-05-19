"""
Escalation router. When policy says "manual_review" or classifier is
uncertain, route the return to a human CS agent.

In production this creates a ticket in the CS tool with pre-filled context
and a 4-hour SLA timer. Here we just log it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..state import ReturnWorkflowState


@dataclass
class EscalationTicket:
    ticket_id: str
    reason: str
    sla_hours: int


def escalate(state: ReturnWorkflowState, reason: str) -> EscalationTicket:
    """Create an escalation ticket. Returns the ticket reference."""
    short = str(state.return_id)[:8].upper()
    return EscalationTicket(
        ticket_id=f"CS-{short}",
        reason=reason,
        sla_hours=4,
    )
