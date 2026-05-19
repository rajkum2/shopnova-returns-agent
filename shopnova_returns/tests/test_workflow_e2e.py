"""
End-to-end workflow tests. The workflow runs synchronously through every
state with mocked LLM and integrations. These tests assert on terminal
outcomes — what a real customer would experience.
"""

from __future__ import annotations

from decimal import Decimal

from shopnova import workflow
from shopnova.state import ReturnState

from tests.fixtures import make_request


def test_size_fit_within_window_auto_refunds() -> None:
    """Happy path: fashion size return inside 14 days → REFUND_COMPLETED."""
    request = make_request(
        item_category="fashion",
        item_price=Decimal("1500"),
        days_since_delivery=5,
        reason="The kurta is too tight, can I exchange or refund?",
    )
    final = workflow.run(request)
    assert final.state == ReturnState.CLOSED
    assert final.refund_completed_at is not None
    assert final.refund_transaction_id is not None
    assert final.policy_decision.refund_amount == Decimal("1500")


def test_outside_window_rejected_with_customer_notice() -> None:
    """45 days out → REJECTED. Customer message drafted; no refund."""
    request = make_request(
        item_category="fashion",
        days_since_delivery=45,
        reason="The shirt doesn't fit",
    )
    final = workflow.run(request)
    assert final.state == ReturnState.REJECTED
    assert final.refund_transaction_id is None
    assert final.last_customer_message is not None


def test_high_value_routes_to_human() -> None:
    """₹20k laptop defect → AMBIGUOUS_ROUTE_TO_HUMAN, no auto-refund."""
    request = make_request(
        item_category="electronics",
        item_price=Decimal("20000"),
        days_since_delivery=3,
        reason="Laptop screen has a defect, cracked stitching",
        photos=["https://example.com/p1.jpg", "https://example.com/p2.jpg"],
    )
    final = workflow.run(request)
    assert final.state == ReturnState.AMBIGUOUS_ROUTE_TO_HUMAN
    assert final.refund_transaction_id is None


def test_fraud_flagged_customer_routes_to_human() -> None:
    """5+ returns this quarter → manual review even on a clear case."""
    request = make_request(
        item_category="fashion",
        days_since_delivery=3,
        reason="The shirt is too tight",
        customer_returns_this_quarter=5,
    )
    final = workflow.run(request)
    assert final.state == ReturnState.AMBIGUOUS_ROUTE_TO_HUMAN


def test_change_of_mind_after_7_days_rejected() -> None:
    request = make_request(
        item_category="fashion",
        days_since_delivery=10,
        reason="I changed my mind, don't want it anymore",
    )
    final = workflow.run(request)
    assert final.state == ReturnState.REJECTED


def test_workflow_always_produces_audit_trail() -> None:
    """Every return generates a non-empty event log + audit rows."""
    request = make_request(
        item_category="fashion",
        days_since_delivery=5,
        reason="Too tight, doesn't fit",
    )
    final = workflow.run(request)
    assert len(final.event_log) >= 4
    # Every transition has a recorded actor
    assert all(e.actor for e in final.event_log)


def test_cost_accounting_is_recorded() -> None:
    """Workflow accumulates LLM + handler cost on the state object."""
    request = make_request(
        item_category="fashion",
        days_since_delivery=5,
        reason="The shirt is too tight",
    )
    final = workflow.run(request)
    # Mock-mode cost is small but non-zero (classifier + drafter)
    assert final.cost_so_far_inr > Decimal("0")
    # And bounded — should never blow past ₹5 in mock mode
    assert final.cost_so_far_inr < Decimal("5")
