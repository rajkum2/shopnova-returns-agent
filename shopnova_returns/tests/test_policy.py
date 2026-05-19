"""
Policy evaluator unit tests.

Goal: every branch of policy_evaluator.py exercised. Production target is 95%
line coverage; this prototype covers the major decision paths.
"""

from __future__ import annotations

from decimal import Decimal

from shopnova.handlers.policy_evaluator import PolicyEvaluator
from shopnova.state import ReturnCategory

from tests.fixtures import state_with


def setup_module() -> None:
    """Single shared evaluator for the test module."""
    global policy
    policy = PolicyEvaluator(version="v1.0.0")


# ---------------------------------------------------------------------------
# Hard rules
# ---------------------------------------------------------------------------


def test_outside_return_window_is_rejected() -> None:
    state = state_with(category=ReturnCategory.SIZE_FIT, days_since_delivery=45)
    decision = policy.evaluate(state)
    assert decision.decision == "reject"
    assert "return window" in decision.reason


def test_high_value_routes_to_manual_review() -> None:
    state = state_with(
        category=ReturnCategory.QUALITY_DEFECT,
        item_price=Decimal("20000"),
        days_since_delivery=3,
    )
    decision = policy.evaluate(state)
    assert decision.decision == "manual_review"
    assert "high-value" in decision.reason.lower()


def test_fraud_flagged_routes_to_manual_review() -> None:
    state = state_with(
        category=ReturnCategory.SIZE_FIT,
        days_since_delivery=3,
        customer_returns_this_quarter=5,
    )
    decision = policy.evaluate(state)
    assert decision.decision == "manual_review"
    assert "quarter" in decision.reason


# ---------------------------------------------------------------------------
# Size/fit
# ---------------------------------------------------------------------------


def test_size_fit_fashion_within_window_approves_full_refund() -> None:
    state = state_with(category=ReturnCategory.SIZE_FIT, days_since_delivery=5)
    decision = policy.evaluate(state)
    assert decision.decision == "approve"
    assert decision.refund_amount == state.item_price
    assert decision.refund_method == "original_payment"
    assert decision.customer_pays_return_shipping is False


def test_size_fit_fashion_late_returns_partial_store_credit() -> None:
    state = state_with(category=ReturnCategory.SIZE_FIT, days_since_delivery=20)
    decision = policy.evaluate(state)
    assert decision.decision == "partial"
    assert decision.refund_method == "store_credit"
    # 80% of ₹1500 = ₹1200
    assert decision.refund_amount == Decimal("1200.00")
    assert decision.customer_pays_return_shipping is True


def test_size_fit_on_non_fashion_goes_to_manual_review() -> None:
    state = state_with(
        category=ReturnCategory.SIZE_FIT,
        item_category="electronics",
        days_since_delivery=3,
    )
    decision = policy.evaluate(state)
    assert decision.decision == "manual_review"


# ---------------------------------------------------------------------------
# Quality defect
# ---------------------------------------------------------------------------


def test_quality_defect_with_strong_evidence_approves() -> None:
    state = state_with(
        category=ReturnCategory.QUALITY_DEFECT, evidence_strength="strong",
    )
    decision = policy.evaluate(state)
    assert decision.decision == "approve"


def test_quality_defect_with_no_evidence_routes_to_manual() -> None:
    state = state_with(
        category=ReturnCategory.QUALITY_DEFECT, evidence_strength="none",
    )
    decision = policy.evaluate(state)
    assert decision.decision == "manual_review"


def test_quality_defect_weak_evidence_routes_to_manual() -> None:
    state = state_with(
        category=ReturnCategory.QUALITY_DEFECT, evidence_strength="weak",
    )
    decision = policy.evaluate(state)
    assert decision.decision == "manual_review"


def test_quality_defect_with_high_defect_seller_approves_without_photos() -> None:
    state = state_with(
        category=ReturnCategory.QUALITY_DEFECT,
        evidence_strength="none",
        seller_is_flagged_high_defect=True,
    )
    decision = policy.evaluate(state)
    assert decision.decision == "approve"
    assert "high-defect" in decision.reason


# ---------------------------------------------------------------------------
# Change of mind
# ---------------------------------------------------------------------------


def test_change_of_mind_within_7_days_low_value_full_refund() -> None:
    state = state_with(
        category=ReturnCategory.CHANGE_OF_MIND,
        item_price=Decimal("1500"),
        days_since_delivery=3,
    )
    decision = policy.evaluate(state)
    assert decision.decision == "approve"
    assert decision.refund_amount == Decimal("1500")
    assert decision.customer_pays_return_shipping is True


def test_change_of_mind_within_7_days_high_value_restocking_fee() -> None:
    state = state_with(
        category=ReturnCategory.CHANGE_OF_MIND,
        item_price=Decimal("5000"),
        days_since_delivery=3,
    )
    decision = policy.evaluate(state)
    assert decision.decision == "partial"
    # 10% restocking on ₹5000 → ₹4500
    assert decision.refund_amount == Decimal("4500.00")
    assert decision.restocking_fee_pct == 10


def test_change_of_mind_after_7_days_rejected() -> None:
    state = state_with(
        category=ReturnCategory.CHANGE_OF_MIND,
        days_since_delivery=10,
    )
    decision = policy.evaluate(state)
    assert decision.decision == "reject"


# ---------------------------------------------------------------------------
# Damaged in transit
# ---------------------------------------------------------------------------


def test_damaged_transit_within_7_days_with_evidence_approves() -> None:
    state = state_with(
        category=ReturnCategory.DAMAGED_IN_TRANSIT,
        days_since_delivery=2,
        evidence_strength="strong",
    )
    decision = policy.evaluate(state)
    assert decision.decision == "approve"
    assert decision.requires_inspection is False  # already damaged


def test_damaged_transit_after_7_days_rejected() -> None:
    state = state_with(
        category=ReturnCategory.DAMAGED_IN_TRANSIT,
        days_since_delivery=10,
        evidence_strength="strong",
    )
    decision = policy.evaluate(state)
    assert decision.decision == "reject"


def test_damaged_transit_without_evidence_goes_to_manual() -> None:
    state = state_with(
        category=ReturnCategory.DAMAGED_IN_TRANSIT,
        days_since_delivery=2,
        evidence_strength="none",
    )
    decision = policy.evaluate(state)
    assert decision.decision == "manual_review"


# ---------------------------------------------------------------------------
# Late delivery
# ---------------------------------------------------------------------------


def test_late_delivery_within_14_days_approves() -> None:
    state = state_with(
        category=ReturnCategory.LATE_DELIVERY, days_since_delivery=10,
    )
    decision = policy.evaluate(state)
    assert decision.decision == "approve"


def test_late_delivery_after_14_days_rejected() -> None:
    state = state_with(
        category=ReturnCategory.LATE_DELIVERY, days_since_delivery=20,
    )
    decision = policy.evaluate(state)
    assert decision.decision == "reject"


# ---------------------------------------------------------------------------
# Unknown / OTHER
# ---------------------------------------------------------------------------


def test_other_category_routes_to_manual() -> None:
    state = state_with(category=ReturnCategory.OTHER, days_since_delivery=3)
    decision = policy.evaluate(state)
    assert decision.decision == "manual_review"


def test_wrong_item_with_strong_evidence_approves() -> None:
    state = state_with(
        category=ReturnCategory.WRONG_ITEM, evidence_strength="strong",
    )
    decision = policy.evaluate(state)
    assert decision.decision == "approve"


def test_not_as_described_without_evidence_goes_to_manual() -> None:
    state = state_with(
        category=ReturnCategory.NOT_AS_DESCRIBED, evidence_strength="none",
    )
    decision = policy.evaluate(state)
    assert decision.decision == "manual_review"
