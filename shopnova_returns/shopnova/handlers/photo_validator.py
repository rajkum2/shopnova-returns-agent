"""
Photo validator. Vision LLM extracts per-photo facts; pure code aggregates.

The LLM never decides the overall evidence strength. That's a code function
of per-photo facts. This is the workflow pattern in miniature: narrow LLM
tasks, deterministic synthesis.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any, Literal

from pydantic import ValidationError

from ..integrations import llm
from ..state import PhotoEvidence, PhotoValidationResult, ReturnCategory


def _compute_evidence_strength(photos: list[PhotoEvidence]) -> Literal["strong", "moderate", "weak", "none"]:
    """Pure code. Doesn't trust the LLM to summarize."""
    if not photos:
        return "none"

    clear_with_issue = [
        p for p in photos
        if p.photo_quality == "clear"
        and p.item_visible
        and p.issue_visible
        and not p.tampering_signs
    ]

    if len(clear_with_issue) >= 2:
        max_sev_rank = max(
            {"minor": 1, "moderate": 2, "severe": 3}.get(p.issue_severity or "minor", 1)
            for p in clear_with_issue
        )
        return "strong" if max_sev_rank >= 2 else "moderate"

    if len(clear_with_issue) == 1:
        return "moderate"

    if any(p.photo_quality == "blurry" and p.item_visible for p in photos):
        return "weak"

    return "none"


def validate(photo_urls: list[str], expected_category: ReturnCategory) -> PhotoValidationResult:
    """
    Run photo validation. Returns a typed PhotoValidationResult.

    Does not mutate state. Workflow caller writes the result back.
    """
    if not photo_urls:
        return PhotoValidationResult(
            photos=[],
            overall_evidence_strength="none",
            cost_inr=Decimal("0"),
        )

    call = llm.validate_photos(
        photo_urls=photo_urls,
        expected_category=expected_category.value.upper(),
    )

    try:
        raw: list[dict[str, Any]] = json.loads(call.text)
        photos = [PhotoEvidence(**p) for p in raw]
    except (json.JSONDecodeError, ValidationError, TypeError):
        # LLM emitted malformed output. Treat as no evidence; workflow will
        # route to human review.
        return PhotoValidationResult(
            photos=[],
            overall_evidence_strength="none",
            cost_inr=call.cost_inr,
        )

    strength = _compute_evidence_strength(photos)
    return PhotoValidationResult(
        photos=photos,
        overall_evidence_strength=strength,
        cost_inr=call.cost_inr,
    )
