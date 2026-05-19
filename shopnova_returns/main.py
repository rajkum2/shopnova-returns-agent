"""
ShopNova returns workflow — demo entry point.

Runs 5 sample returns through the workflow and prints a readable summary
of each one. Showcases:
  - happy-path auto-refund
  - outside-window rejection
  - high-value escalation
  - fraud-flagged escalation
  - change-of-mind with restocking fee
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

from shopnova import workflow
from shopnova.audit import audit_log
from shopnova.observability import setup_logging
from shopnova.state import ReturnRequest


def _make_request(
    *,
    label: str,
    item_category: str,
    item_price: Decimal,
    days_since_delivery: int,
    reason: str,
    photos: list[str] | None = None,
    customer_returns_this_quarter: int = 1,
) -> tuple[str, ReturnRequest]:
    delivered = datetime.now(timezone.utc) - timedelta(days=days_since_delivery)
    req = ReturnRequest(
        order_id=uuid4(),
        customer_id=uuid4(),
        seller_id=uuid4(),
        order_total=item_price,
        order_delivered_at=delivered,
        item_sku=f"SKU-{label}",
        item_category=item_category,
        item_price=item_price,
        customer_reason_text=reason,
        customer_photos=photos or [],
        customer_returns_this_quarter=customer_returns_this_quarter,
    )
    return label, req


SAMPLES = [
    _make_request(
        label="size-fit-happy",
        item_category="fashion",
        item_price=Decimal("1800"),
        days_since_delivery=4,
        reason="The kurta is too tight, can I exchange or get a refund?",
        photos=["https://cdn.shopnova.in/r/p1.jpg", "https://cdn.shopnova.in/r/p2.jpg"],
    ),
    _make_request(
        label="outside-window",
        item_category="fashion",
        item_price=Decimal("2200"),
        days_since_delivery=45,
        reason="The shirt doesn't fit anymore, can I return it?",
    ),
    _make_request(
        label="high-value-electronics",
        item_category="electronics",
        item_price=Decimal("22000"),
        days_since_delivery=3,
        reason="Laptop screen has visible damage, broken on arrival",
        photos=["https://cdn.shopnova.in/r/lap1.jpg"],
    ),
    _make_request(
        label="fraud-flagged",
        item_category="fashion",
        item_price=Decimal("1100"),
        days_since_delivery=2,
        reason="The dress is too loose",
        customer_returns_this_quarter=6,
    ),
    _make_request(
        label="change-of-mind-restocking",
        item_category="home",
        item_price=Decimal("4500"),
        days_since_delivery=3,
        reason="I changed my mind, no longer want this lamp",
    ),
]


def _print_summary(label: str, state) -> None:
    s = state.summary()
    print(f"\n--- {label} ---")
    print(f"  final state:    {s['state']}")
    print(f"  category:       {s['category']}")
    print(f"  decision:       {s['decision']}")
    print(f"  refund amount:  ₹{s['refund_amount']}")
    print(f"  refund done:    {s['refund_completed']}")
    print(f"  transitions:    {s['transitions']}")
    print(f"  cost (INR):     ₹{s['cost_so_far_inr']:.4f}")
    if state.last_customer_message:
        print(f"  customer msg:   {state.last_customer_message[:120]}...")


def main() -> None:
    setup_logging()
    print("ShopNova returns workflow — running 5 sample returns")
    print("=" * 60)

    for label, request in SAMPLES:
        final_state = workflow.run(request)
        _print_summary(label, final_state)

    print("\n" + "=" * 60)
    print(f"Audit log rows total: {len(audit_log)}")
    print("Sample audit rows:")
    for row in audit_log.all_rows()[:5]:
        print(
            f"  [{row.timestamp.strftime('%H:%M:%S')}] "
            f"{row.actor:20s} {row.from_state.value:25s} → {row.to_state.value:25s} "
            f"₹{row.cost_delta_inr:.4f}"
        )
    print(f"  ... ({len(audit_log) - 5} more rows)")


if __name__ == "__main__":
    main()
