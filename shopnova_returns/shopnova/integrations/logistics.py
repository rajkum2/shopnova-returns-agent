"""
Mock logistics partner (Delhivery-like).

Production would wrap retries, circuit breakers, idempotency keys, and a
fallback partner. Here we just return realistic-looking IDs deterministically.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass
class PickupResult:
    pickup_id: str
    scheduled_for: datetime
    partner: str
    success: bool


def schedule_pickup(
    return_id: str,
    address_hint: str = "default-address",
    partner_pref: str = "delhivery",
) -> PickupResult:
    """Schedule a reverse-logistics pickup. Idempotent on return_id."""
    digest = hashlib.md5(f"{return_id}|{partner_pref}".encode()).hexdigest()[:8].upper()
    pickup_id = f"PKP-{digest}"
    # Pickup typically the next business day
    scheduled_for = datetime.now(timezone.utc) + timedelta(days=1)
    return PickupResult(
        pickup_id=pickup_id,
        scheduled_for=scheduled_for,
        partner=partner_pref,
        success=True,
    )
