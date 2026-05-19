"""
Typed state for the returns workflow.

Every field has a purpose. No dicts with magic strings. Pydantic validates
on construction; the state object is the contract between handlers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class ReturnState(str, Enum):
    """States in the return lifecycle. Every transition is logged."""

    NEW = "new"
    CLASSIFYING = "classifying"
    VALIDATING = "validating"
    AMBIGUOUS_ROUTE_TO_HUMAN = "ambiguous_route_to_human"
    HUMAN_REVIEWING = "human_reviewing"
    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    APPROVED = "approved"
    REJECTED = "rejected"
    PICKUP_SCHEDULED = "pickup_scheduled"
    AWAITING_PICKUP = "awaiting_pickup"
    PICKED_UP = "picked_up"
    INSPECTED = "inspected"
    QUALITY_FAIL = "quality_fail"
    QUALITY_PASS = "quality_pass"
    REFUND_DENIED = "refund_denied"
    REFUND_INITIATED = "refund_initiated"
    REFUND_COMPLETED = "refund_completed"
    CUSTOMER_NOTIFIED = "customer_notified"
    CLOSED = "closed"
    ARCHIVED = "archived"


# Terminal states — workflow loop exits when state is in this set.
TERMINAL_STATES = {
    ReturnState.CLOSED,
    ReturnState.ARCHIVED,
    ReturnState.REJECTED,
    ReturnState.AMBIGUOUS_ROUTE_TO_HUMAN,  # awaits human action (out of band)
    ReturnState.HUMAN_REVIEWING,
}


class ReturnCategory(str, Enum):
    """Return reason categories. The remaining ~4% routes to OTHER → human."""

    SIZE_FIT = "size_fit"
    QUALITY_DEFECT = "quality_defect"
    WRONG_ITEM = "wrong_item"
    NOT_AS_DESCRIBED = "not_as_described"
    DAMAGED_IN_TRANSIT = "damaged_in_transit"
    CHANGE_OF_MIND = "change_of_mind"
    LATE_DELIVERY = "late_delivery"
    OTHER = "other"


# Categories that require photo evidence before the policy can decide.
PHOTO_REQUIRED_CATEGORIES = {
    ReturnCategory.QUALITY_DEFECT,
    ReturnCategory.WRONG_ITEM,
    ReturnCategory.DAMAGED_IN_TRANSIT,
    ReturnCategory.NOT_AS_DESCRIBED,
}


class ReturnRequest(BaseModel):
    """The input. What a customer files through the app."""

    return_id: UUID = Field(default_factory=uuid4)
    order_id: UUID
    customer_id: UUID
    seller_id: UUID
    tenant_region: Literal["IN", "AE", "SG"] = "IN"

    # Order snapshot
    order_total: Decimal
    order_delivered_at: datetime
    item_sku: str
    item_category: str  # "fashion" | "electronics" | "home" | "beauty"
    item_price: Decimal

    # Customer-provided
    customer_reason_text: str
    customer_photos: list[str] = Field(default_factory=list)
    customer_filed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    # Account context (fed in by the intake layer)
    customer_returns_this_quarter: int = 0
    seller_is_flagged_high_defect: bool = False


class PhotoEvidence(BaseModel):
    """Per-photo facts extracted by the vision LLM."""

    photo_url: str
    photo_quality: Literal["clear", "blurry", "unusable"]
    item_visible: bool
    issue_visible: bool
    issue_type: str | None = None
    issue_severity: Literal["minor", "moderate", "severe"] | None = None
    tampering_signs: bool = False
    confidence: float
    description: str


class PhotoValidationResult(BaseModel):
    photos: list[PhotoEvidence]
    overall_evidence_strength: Literal["strong", "moderate", "weak", "none"]
    cost_inr: Decimal


class PolicyDecision(BaseModel):
    """Output of the (deterministic, code-only) policy evaluator."""

    decision: Literal["approve", "reject", "partial", "manual_review"]
    reason: str
    refund_amount: Decimal
    refund_method: Literal["original_payment", "store_credit"] = "original_payment"
    restocking_fee_pct: int = 0
    requires_pickup: bool = True
    requires_inspection: bool = True
    customer_pays_return_shipping: bool = False


class EventLogEntry(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    from_state: ReturnState
    to_state: ReturnState
    actor: str  # "workflow" | "classifier" | "policy_evaluator" | etc.
    note: str = ""
    cost_delta_inr: Decimal = Decimal("0")


class ReturnWorkflowState(BaseModel):
    """The state object. Flows through every handler. Persisted between transitions."""

    # Identity
    return_id: UUID
    order_id: UUID
    customer_id: UUID
    seller_id: UUID
    tenant_region: Literal["IN", "AE", "SG"]

    # Order snapshot
    order_total: Decimal
    order_delivered_at: datetime
    item_sku: str
    item_category: str
    item_price: Decimal

    # Customer-provided
    customer_reason_text: str
    customer_photos: list[str] = Field(default_factory=list)
    customer_filed_at: datetime
    customer_returns_this_quarter: int = 0
    seller_is_flagged_high_defect: bool = False

    # LLM-extracted
    classified_category: ReturnCategory | None = None
    classification_confidence: float | None = None
    photo_evidence: PhotoValidationResult | None = None

    # Policy decision
    policy_decision: PolicyDecision | None = None

    # Lifecycle
    state: ReturnState = ReturnState.NEW
    iteration_count: int = 0

    # Logistics
    pickup_id: str | None = None
    pickup_scheduled_for: datetime | None = None

    # Inspection
    inspection_passed: bool | None = None
    inspection_notes: str | None = None

    # Refund execution
    refund_transaction_id: str | None = None
    refund_completed_at: datetime | None = None

    # Communications
    last_customer_message: str | None = None
    last_seller_message: str | None = None

    # Audit
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    workflow_version: str = "v1.0.0"
    policy_version: str = "v1.0.0"
    cost_so_far_inr: Decimal = Decimal("0")
    event_log: list[EventLogEntry] = Field(default_factory=list)

    # Compliance flags (derived)
    @property
    def is_high_value(self) -> bool:
        return self.item_price >= Decimal("15000")

    @property
    def is_fraud_flagged(self) -> bool:
        return self.customer_returns_this_quarter >= 4

    @property
    def days_since_delivery(self) -> int:
        return (self.customer_filed_at - self.order_delivered_at).days

    def record_transition(
        self,
        to_state: ReturnState,
        actor: str,
        note: str = "",
        cost_delta_inr: Decimal = Decimal("0"),
    ) -> None:
        """Mutate state with a logged transition. The only way state changes."""
        entry = EventLogEntry(
            from_state=self.state,
            to_state=to_state,
            actor=actor,
            note=note,
            cost_delta_inr=cost_delta_inr,
        )
        self.event_log.append(entry)
        self.state = to_state
        self.cost_so_far_inr += cost_delta_inr

    @classmethod
    def from_request(
        cls,
        request: ReturnRequest,
        workflow_version: str = "v1.0.0",
        policy_version: str = "v1.0.0",
    ) -> "ReturnWorkflowState":
        """Construct fresh workflow state from an intake request."""
        return cls(
            return_id=request.return_id,
            order_id=request.order_id,
            customer_id=request.customer_id,
            seller_id=request.seller_id,
            tenant_region=request.tenant_region,
            order_total=request.order_total,
            order_delivered_at=request.order_delivered_at,
            item_sku=request.item_sku,
            item_category=request.item_category,
            item_price=request.item_price,
            customer_reason_text=request.customer_reason_text,
            customer_photos=request.customer_photos,
            customer_filed_at=request.customer_filed_at,
            customer_returns_this_quarter=request.customer_returns_this_quarter,
            seller_is_flagged_high_defect=request.seller_is_flagged_high_defect,
            workflow_version=workflow_version,
            policy_version=policy_version,
        )

    def summary(self) -> dict[str, Any]:
        """Human-readable summary for logs/demo output."""
        return {
            "return_id": str(self.return_id),
            "state": self.state.value,
            "category": self.classified_category.value if self.classified_category else None,
            "decision": self.policy_decision.decision if self.policy_decision else None,
            "refund_amount": float(self.policy_decision.refund_amount) if self.policy_decision else None,
            "refund_completed": self.refund_completed_at is not None,
            "cost_so_far_inr": float(self.cost_so_far_inr),
            "transitions": len(self.event_log),
        }
