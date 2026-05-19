"""
Realistic customer query examples — full flows through the workflow.

Run with: python examples.py

Each example prints:
  - the customer's actual query
  - order context (price, age, photo count, customer history)
  - step-by-step state transitions with the handler that fired
  - final outcome (decision, refund, customer message)

Covers the 8 categories the classifier emits plus the main edge cases:
  - happy path auto-refund (size fit)
  - LLM photo evidence path (defect, wrong item, damaged in transit)
  - partial refund with restocking fee (change of mind)
  - hard rejection (outside window)
  - high-value escalation (manual review)
  - OTHER → human handoff
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

from shopnova import workflow
from shopnova.observability import setup_logging
from shopnova.state import ReturnRequest


def _make(label, query, item_category, item_price, days_ago,
          photos=None, returns_this_quarter=1):
    return {
        "label": label,
        "request": ReturnRequest(
            order_id=uuid4(),
            customer_id=uuid4(),
            seller_id=uuid4(),
            order_total=item_price,
            order_delivered_at=datetime.now(timezone.utc) - timedelta(days=days_ago),
            item_sku=f"SKU-{label.upper()}",
            item_category=item_category,
            item_price=item_price,
            customer_reason_text=query,
            customer_photos=photos or [],
            customer_returns_this_quarter=returns_this_quarter,
        ),
    }


EXAMPLES = [
    _make(
        "size-fit-happy",
        "The kurta I ordered is too tight, I need to return it.",
        "fashion", Decimal("1800"), days_ago=4,
    ),
    _make(
        "defect-with-photos",
        "The button on this shirt fell off after the first wash.",
        "fashion", Decimal("950"), days_ago=12,
        photos=["https://cdn.shopnova.in/r/btn1.jpg",
                "https://cdn.shopnova.in/r/btn2.jpg"],
    ),
    _make(
        "wrong-item",
        "I ordered a black saree but received a maroon one. "
        "This is the wrong item.",
        "fashion", Decimal("3200"), days_ago=3,
        photos=["https://cdn.shopnova.in/r/wi1.jpg",
                "https://cdn.shopnova.in/r/wi2.jpg"],
    ),
    _make(
        "damaged-transit",
        "My headphones arrived with cracked casing, "
        "the box was crushed in shipping.",
        "electronics", Decimal("2800"), days_ago=2,
        photos=["https://cdn.shopnova.in/r/dmg1.jpg",
                "https://cdn.shopnova.in/r/dmg2.jpg"],
    ),
    _make(
        "change-of-mind",
        "I changed my mind, this lamp doesn't match my room style.",
        "home", Decimal("4500"), days_ago=3,
    ),
    _make(
        "outside-window",
        "Ordered this dress 5 weeks ago, never wore it, "
        "doesn't fit me right.",
        "fashion", Decimal("2400"), days_ago=35,
    ),
    _make(
        "high-value-escalation",
        "Laptop has visible defects, screen has dead pixels everywhere.",
        "electronics", Decimal("22000"), days_ago=4,
        photos=["https://cdn.shopnova.in/r/lap1.jpg",
                "https://cdn.shopnova.in/r/lap2.jpg"],
    ),
    _make(
        "other-unusual",
        "My toddler scribbled on the corner of the box. "
        "Can I still return?",
        "home", Decimal("1500"), days_ago=5,
    ),
]


def _print_flow(example, state):
    label = example["label"]
    req = example["request"]
    days = (datetime.now(timezone.utc) - req.order_delivered_at).days

    print("=" * 78)
    print(f"  {label.upper()}")
    print("=" * 78)
    print(f"Customer says: {req.customer_reason_text!r}")
    print(
        f"Context:       {req.item_category} · ₹{req.item_price} · "
        f"delivered {days}d ago · {len(req.customer_photos)} photo(s) · "
        f"{req.customer_returns_this_quarter} prior returns"
    )
    print()
    print("Flow:")
    for i, e in enumerate(state.event_log, 1):
        cost_str = ""
        if float(e.cost_delta_inr) > 0:
            cost_str = f"  ₹{float(e.cost_delta_inr):.4f}"
        print(
            f"  {i:2}. [{e.actor:>18s}] "
            f"{e.from_state.value:25s} → {e.to_state.value:25s}{cost_str}"
        )
        if e.note:
            note = e.note if len(e.note) < 72 else e.note[:69] + "..."
            print(f"      └ {note}")
    print()
    print(f"Outcome:       {state.state.value}")
    if state.policy_decision:
        d = state.policy_decision
        print(f"Decision:      {d.decision}")
        if d.refund_amount > 0:
            print(f"Refund:        ₹{d.refund_amount} via {d.refund_method}")
        if d.restocking_fee_pct:
            print(f"Restocking:    {d.restocking_fee_pct}%")
    print(f"Total cost:    ₹{float(state.cost_so_far_inr):.4f}")

    if state.last_customer_message:
        msg = state.last_customer_message
        print("Customer message:")
        # wrap to 70-char lines for readability
        words = msg.split()
        line = "  > "
        for w in words:
            if len(line) + len(w) + 1 > 76:
                print(line)
                line = "    " + w
            else:
                line = line + " " + w if line.endswith(">") is False else line + w
        if line.strip():
            print(line)
    print()


def main():
    setup_logging(level=logging.WARNING)  # suppress per-step info logs
    print(f"ShopNova returns workflow — {len(EXAMPLES)} example customer queries\n")
    for ex in EXAMPLES:
        state = workflow.run(ex["request"])
        _print_flow(ex, state)


if __name__ == "__main__":
    main()
