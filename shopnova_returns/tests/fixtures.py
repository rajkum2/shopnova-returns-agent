"""Reusable test fixtures."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

from shopnova.state import (
    PhotoEvidence,
    PhotoValidationResult,
    ReturnCategory,
    ReturnRequest,
    ReturnWorkflowState,
)


def make_request(
    item_category: str = "fashion",
    item_price: Decimal = Decimal("1500"),
    days_since_delivery: int = 5,
    reason: str = "The shirt is too tight",
    photos: list[str] | None = None,
    customer_returns_this_quarter: int = 1,
    seller_is_flagged_high_defect: bool = False,
    item_sku: str = "FASH-KURTA-001",
) -> ReturnRequest:
    delivered = datetime.now(timezone.utc) - timedelta(days=days_since_delivery)
    return ReturnRequest(
        order_id=uuid4(),
        customer_id=uuid4(),
        seller_id=uuid4(),
        order_total=item_price,
        order_delivered_at=delivered,
        item_sku=item_sku,
        item_category=item_category,
        item_price=item_price,
        customer_reason_text=reason,
        customer_photos=photos or [],
        customer_returns_this_quarter=customer_returns_this_quarter,
        seller_is_flagged_high_defect=seller_is_flagged_high_defect,
    )


def state_with(
    category: ReturnCategory,
    item_category: str = "fashion",
    item_price: Decimal = Decimal("1500"),
    days_since_delivery: int = 5,
    evidence_strength: str = "strong",
    customer_returns_this_quarter: int = 1,
    seller_is_flagged_high_defect: bool = False,
) -> ReturnWorkflowState:
    req = make_request(
        item_category=item_category,
        item_price=item_price,
        days_since_delivery=days_since_delivery,
        customer_returns_this_quarter=customer_returns_this_quarter,
        seller_is_flagged_high_defect=seller_is_flagged_high_defect,
    )
    state = ReturnWorkflowState.from_request(req)
    state.classified_category = category
    state.classification_confidence = 0.95

    # Build a matching photo evidence stub
    if evidence_strength == "strong":
        photos = [
            PhotoEvidence(
                photo_url="https://example.com/p1.jpg",
                photo_quality="clear",
                item_visible=True,
                issue_visible=True,
                issue_type="broken",
                issue_severity="severe",
                tampering_signs=False,
                confidence=0.9,
                description="Clear damage visible",
            ),
            PhotoEvidence(
                photo_url="https://example.com/p2.jpg",
                photo_quality="clear",
                item_visible=True,
                issue_visible=True,
                issue_type="broken",
                issue_severity="severe",
                tampering_signs=False,
                confidence=0.9,
                description="Confirmation photo",
            ),
        ]
        state.photo_evidence = PhotoValidationResult(
            photos=photos, overall_evidence_strength="strong", cost_inr=Decimal("1.50"),
        )
    elif evidence_strength == "weak":
        state.photo_evidence = PhotoValidationResult(
            photos=[], overall_evidence_strength="weak", cost_inr=Decimal("1.50"),
        )
    elif evidence_strength == "none":
        state.photo_evidence = PhotoValidationResult(
            photos=[], overall_evidence_strength="none", cost_inr=Decimal("0"),
        )
    return state
