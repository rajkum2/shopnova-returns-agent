"""
The policy evaluator.

ZERO LLM CALLS. This is the business logic, in deterministic, versioned,
unit-tested code. Finance can read it. Legal can audit it. Engineers can
unit-test every branch.

When policy changes, this file changes. The change is a code PR.

Every branch returns a PolicyDecision. There are no implicit fallthroughs.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ..state import (
    PhotoValidationResult,
    PolicyDecision,
    ReturnCategory,
    ReturnWorkflowState,
)


# ---------------------------------------------------------------------------
# Versioned policy configuration. In production, this is a YAML/JSON file
# loaded by version, signed off by finance+legal, and stamped onto the audit
# row. Here we hold it inline for readability.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyConfig:
    version: str
    max_return_window_days: int = 30
    fashion_size_fit_window_days: int = 14
    high_value_threshold_inr: Decimal = Decimal("15000")
    fraud_threshold_returns_per_quarter: int = 4
    change_of_mind_restocking_fee_pct: int = 10
    change_of_mind_low_value_threshold_inr: Decimal = Decimal("2000")
    late_size_credit_pct: Decimal = Decimal("0.80")


POLICIES: dict[str, PolicyConfig] = {
    "v1.0.0": PolicyConfig(version="v1.0.0"),
}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


class PolicyEvaluator:
    """
    Pure deterministic policy. No LLM calls.
    Versioned. Auditable. Unit-tested to 95% line coverage in tests/test_policy.py.
    """

    def __init__(self, version: str = "v1.0.0"):
        if version not in POLICIES:
            raise ValueError(f"Unknown policy version: {version}")
        self.version = version
        self.config = POLICIES[version]

    def evaluate(self, state: ReturnWorkflowState) -> PolicyDecision:
        """The decision matrix. Every return passes through here."""
        # ---- Hard rules first (fastest paths to terminal decisions) -------
        days = state.days_since_delivery

        if days > self.config.max_return_window_days:
            return self._reject(
                f"Order delivered {days} days ago; return window is "
                f"{self.config.max_return_window_days} days"
            )

        if state.is_fraud_flagged:
            return self._manual_review(
                f"Customer has {state.customer_returns_this_quarter} returns this "
                f"quarter (threshold: {self.config.fraud_threshold_returns_per_quarter})"
            )

        if state.is_high_value:
            return self._manual_review(
                f"High-value return (₹{state.item_price}); requires senior review"
            )

        # ---- Per-category dispatch ---------------------------------------
        if state.classified_category is None:
            return self._manual_review("Return not classified")

        cat = state.classified_category
        if cat == ReturnCategory.SIZE_FIT:
            return self._eval_size_fit(state, days)
        if cat == ReturnCategory.QUALITY_DEFECT:
            return self._eval_quality_defect(state, state.photo_evidence, days)
        if cat == ReturnCategory.WRONG_ITEM:
            return self._eval_wrong_item(state, state.photo_evidence)
        if cat == ReturnCategory.DAMAGED_IN_TRANSIT:
            return self._eval_damaged_transit(state, state.photo_evidence, days)
        if cat == ReturnCategory.CHANGE_OF_MIND:
            return self._eval_change_of_mind(state, days)
        if cat == ReturnCategory.NOT_AS_DESCRIBED:
            return self._eval_not_as_described(state, state.photo_evidence)
        if cat == ReturnCategory.LATE_DELIVERY:
            return self._eval_late_delivery(state, days)

        # ReturnCategory.OTHER
        return self._manual_review("Return reason did not fit a known category")

    # -----------------------------------------------------------------------
    # Per-category logic
    # -----------------------------------------------------------------------

    def _eval_size_fit(self, state: ReturnWorkflowState, days: int) -> PolicyDecision:
        if state.item_category != "fashion":
            return self._manual_review("Size/fit claim on a non-fashion item")

        if days <= self.config.fashion_size_fit_window_days:
            return PolicyDecision(
                decision="approve",
                reason="Within size-fit window; standard fashion return",
                refund_amount=state.item_price,
                refund_method="original_payment",
                restocking_fee_pct=0,
                requires_pickup=True,
                requires_inspection=True,
                customer_pays_return_shipping=False,
            )

        if days <= self.config.max_return_window_days:
            credit_amount = (state.item_price * self.config.late_size_credit_pct).quantize(
                Decimal("0.01")
            )
            return PolicyDecision(
                decision="partial",
                reason="Late size return; store credit at 80% offered",
                refund_amount=credit_amount,
                refund_method="store_credit",
                restocking_fee_pct=20,
                requires_pickup=True,
                requires_inspection=True,
                customer_pays_return_shipping=True,
            )

        return self._reject("Outside size-fit window")

    def _eval_quality_defect(
        self,
        state: ReturnWorkflowState,
        evidence: PhotoValidationResult | None,
        days: int,
    ) -> PolicyDecision:
        if days > self.config.max_return_window_days:
            return self._reject("Defect claim outside warranty window")

        # Seller-side trust: flagged high-defect sellers get auto-approval
        # without requiring photos (the policy bears the loss).
        if state.seller_is_flagged_high_defect:
            return PolicyDecision(
                decision="approve",
                reason="Seller flagged as high-defect; auto-approve",
                refund_amount=state.item_price,
                refund_method="original_payment",
                restocking_fee_pct=0,
                requires_pickup=True,
                requires_inspection=False,
                customer_pays_return_shipping=False,
            )

        if evidence is None or evidence.overall_evidence_strength == "none":
            return self._manual_review("Defect claim without photo evidence")

        if evidence.overall_evidence_strength == "weak":
            return self._manual_review("Weak photo evidence; needs human assessment")

        return PolicyDecision(
            decision="approve",
            reason=f"Quality defect with {evidence.overall_evidence_strength} photo evidence",
            refund_amount=state.item_price,
            refund_method="original_payment",
            restocking_fee_pct=0,
            requires_pickup=True,
            requires_inspection=True,
            customer_pays_return_shipping=False,
        )

    def _eval_wrong_item(
        self, state: ReturnWorkflowState, evidence: PhotoValidationResult | None
    ) -> PolicyDecision:
        if evidence is None or evidence.overall_evidence_strength in ("none", "weak"):
            return self._manual_review("Wrong-item claim without strong photo evidence")
        return PolicyDecision(
            decision="approve",
            reason="Wrong item with photo evidence; ShopNova at fault",
            refund_amount=state.item_price,
            refund_method="original_payment",
            restocking_fee_pct=0,
            requires_pickup=True,
            requires_inspection=True,
            customer_pays_return_shipping=False,
        )

    def _eval_damaged_transit(
        self,
        state: ReturnWorkflowState,
        evidence: PhotoValidationResult | None,
        days: int,
    ) -> PolicyDecision:
        if days > 7:
            return self._reject(
                "Transit damage must be reported within 7 days of delivery"
            )
        if evidence is None or evidence.overall_evidence_strength in ("none", "weak"):
            return self._manual_review("Transit damage requires photo evidence")
        return PolicyDecision(
            decision="approve",
            reason="Damaged in transit; carrier insurance claim",
            refund_amount=state.item_price,
            refund_method="original_payment",
            restocking_fee_pct=0,
            requires_pickup=True,
            requires_inspection=False,  # already damaged; no point inspecting
            customer_pays_return_shipping=False,
        )

    def _eval_change_of_mind(self, state: ReturnWorkflowState, days: int) -> PolicyDecision:
        if days > 7:
            return PolicyDecision(
                decision="reject",
                reason="Change-of-mind returns must be filed within 7 days",
                refund_amount=Decimal("0"),
            )

        if state.item_price < self.config.change_of_mind_low_value_threshold_inr:
            return PolicyDecision(
                decision="approve",
                reason="Low-value change-of-mind; full refund, customer pays return shipping",
                refund_amount=state.item_price,
                refund_method="original_payment",
                restocking_fee_pct=0,
                requires_pickup=True,
                requires_inspection=True,
                customer_pays_return_shipping=True,
            )

        # Higher-value: restocking fee applies
        fee_pct = self.config.change_of_mind_restocking_fee_pct
        net_refund = (
            state.item_price * (Decimal(100 - fee_pct) / Decimal(100))
        ).quantize(Decimal("0.01"))
        return PolicyDecision(
            decision="partial",
            reason=f"Change-of-mind on ₹{state.item_price}; {fee_pct}% restocking fee applies",
            refund_amount=net_refund,
            refund_method="original_payment",
            restocking_fee_pct=fee_pct,
            requires_pickup=True,
            requires_inspection=True,
            customer_pays_return_shipping=False,
        )

    def _eval_not_as_described(
        self, state: ReturnWorkflowState, evidence: PhotoValidationResult | None
    ) -> PolicyDecision:
        if evidence is None or evidence.overall_evidence_strength in ("none", "weak"):
            return self._manual_review("Not-as-described claim needs photo evidence")
        return PolicyDecision(
            decision="approve",
            reason="Item materially different from listing; seller at fault",
            refund_amount=state.item_price,
            refund_method="original_payment",
            restocking_fee_pct=0,
            requires_pickup=True,
            requires_inspection=True,
            customer_pays_return_shipping=False,
        )

    def _eval_late_delivery(self, state: ReturnWorkflowState, days: int) -> PolicyDecision:
        # Customer no longer needs the item; we accept but limit window
        if days > 14:
            return self._reject("Late-delivery return must be filed within 14 days")
        return PolicyDecision(
            decision="approve",
            reason="Item arrived past customer's need-by; courtesy return",
            refund_amount=state.item_price,
            refund_method="original_payment",
            restocking_fee_pct=0,
            requires_pickup=True,
            requires_inspection=True,
            customer_pays_return_shipping=False,
        )

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _reject(self, reason: str) -> PolicyDecision:
        return PolicyDecision(
            decision="reject",
            reason=reason,
            refund_amount=Decimal("0"),
            refund_method="original_payment",
            restocking_fee_pct=0,
            requires_pickup=False,
            requires_inspection=False,
            customer_pays_return_shipping=False,
        )

    def _manual_review(self, reason: str) -> PolicyDecision:
        return PolicyDecision(
            decision="manual_review",
            reason=reason,
            refund_amount=Decimal("0"),
            refund_method="original_payment",
            restocking_fee_pct=0,
            requires_pickup=False,
            requires_inspection=False,
            customer_pays_return_shipping=False,
        )
