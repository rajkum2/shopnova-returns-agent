"""
Pickup scheduler. Pure code. Integrates with logistics partner.

In production this pauses the workflow until a pickup webhook fires. In the
prototype we simulate by stamping a future pickup date and moving on.
"""

from __future__ import annotations

from datetime import datetime

from ..integrations.logistics import schedule_pickup as _logistics_schedule
from ..state import ReturnWorkflowState


def schedule(state: ReturnWorkflowState) -> tuple[str, datetime]:
    """Returns (pickup_id, scheduled_for). Idempotent on return_id."""
    result = _logistics_schedule(
        return_id=str(state.return_id),
        partner_pref="delhivery",
    )
    if not result.success:
        raise RuntimeError("Pickup scheduling failed")
    return result.pickup_id, result.scheduled_for
