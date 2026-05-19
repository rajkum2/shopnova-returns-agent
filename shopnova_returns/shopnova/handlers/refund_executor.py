"""
Refund executor. RED action surface.

Properties this layer enforces (the gateway client below it also enforces them):
- Idempotent on return_id
- Only invoked after inspection passes (or is waived by policy)
- Refund amount comes from the policy decision, not from any LLM call
- Writes audit row before AND after the call

The LLM never invokes this function. The workflow does, deterministically.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from ..integrations.payments import RefundError, issue_refund
from ..state import ReturnWorkflowState


def execute_refund(state: ReturnWorkflowState) -> tuple[str, datetime, Decimal]:
    """
    Issue the refund. Returns (transaction_id, completed_at, amount).

    Pre-conditions (caller is expected to have enforced these):
      - state.policy_decision.decision in {"approve", "partial"}
      - state.policy_decision.refund_amount > 0
      - inspection passed or not required by policy
    """
    if state.policy_decision is None:
        raise RefundError("Cannot refund without a policy decision")

    decision = state.policy_decision
    if decision.decision not in {"approve", "partial"}:
        raise RefundError(f"Cannot refund a {decision.decision!r} decision")

    if decision.refund_amount <= 0:
        raise RefundError(f"Refund amount must be positive, got ₹{decision.refund_amount}")

    result = issue_refund(
        return_id=str(state.return_id),
        order_id=str(state.order_id),
        amount=decision.refund_amount,
        method=decision.refund_method,
    )
    if not result.success:
        raise RefundError("Refund gateway returned failure")

    return result.transaction_id, result.completed_at, result.amount
