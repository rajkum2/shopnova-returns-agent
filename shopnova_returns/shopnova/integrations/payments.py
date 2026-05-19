"""
Mock payment gateway (Razorpay-like).

RED action surface. The real implementation has:
  - Idempotency key on (return_id, refund_amount)
  - MFA-protected admin override path
  - Reconciliation feed to finance
  - Audit row written before the API call, updated after

This mock returns a deterministic transaction ID and simulates success.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal


class RefundError(Exception):
    """Raised when a refund cannot be processed. Workflow should not retry blindly."""


@dataclass
class RefundResult:
    transaction_id: str
    amount: Decimal
    method: str
    completed_at: datetime
    success: bool


def issue_refund(
    return_id: str,
    order_id: str,
    amount: Decimal,
    method: str = "original_payment",
) -> RefundResult:
    """
    Issue a refund. Idempotent on (return_id) — same return_id always returns
    the same transaction_id.

    In production this is the most heavily-guarded surface. The workflow
    layer above this:
      - Has already written the audit row "refund_initiated"
      - Has confirmed inspection passed
      - Has the policy decision in state
      - Will write "refund_completed" only after a successful response

    The LLM never invokes this function.
    """
    if amount <= 0:
        raise RefundError(f"Refund amount must be positive (got ₹{amount})")
    if method not in {"original_payment", "store_credit"}:
        raise RefundError(f"Unsupported refund method: {method}")

    digest = hashlib.md5(f"refund|{return_id}".encode()).hexdigest()[:10].upper()
    txn_id = f"RZP-{digest}"
    return RefundResult(
        transaction_id=txn_id,
        amount=amount,
        method=method,
        completed_at=datetime.now(timezone.utc),
        success=True,
    )
