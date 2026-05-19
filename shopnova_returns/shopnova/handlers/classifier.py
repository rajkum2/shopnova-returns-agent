"""
Classifier handler. Entry point of every return.

Design constraints:
- Latency target: <500ms p95
- Cost target: <₹0.10 per call
- Accuracy target: >94% (vs human baseline ~91%)
- Output: single token, one of 8 letters

Failure mode: if the LLM emits anything other than A-H, route to OTHER → human.
"""

from __future__ import annotations

from decimal import Decimal

from ..integrations import llm
from ..state import ReturnCategory, ReturnWorkflowState


_LETTER_TO_CATEGORY = {
    "A": ReturnCategory.SIZE_FIT,
    "B": ReturnCategory.QUALITY_DEFECT,
    "C": ReturnCategory.WRONG_ITEM,
    "D": ReturnCategory.NOT_AS_DESCRIBED,
    "E": ReturnCategory.DAMAGED_IN_TRANSIT,
    "F": ReturnCategory.CHANGE_OF_MIND,
    "G": ReturnCategory.LATE_DELIVERY,
    "H": ReturnCategory.OTHER,
}


def classify(state: ReturnWorkflowState) -> tuple[ReturnCategory, float, Decimal, str]:
    """
    Run classification. Returns (category, confidence, cost_inr, mode).

    Does not mutate state. The workflow caller writes the result back.
    """
    call = llm.classify_return_category(
        customer_text=state.customer_reason_text,
        item_category=state.item_category,
        n_photos=len(state.customer_photos),
    )
    letter = call.text.strip().upper()
    if letter not in _LETTER_TO_CATEGORY:
        # Constrained-output guarantee failed. Route to OTHER (which is human-handled).
        return ReturnCategory.OTHER, 0.0, call.cost_inr, call.mode
    return _LETTER_TO_CATEGORY[letter], 0.95, call.cost_inr, call.mode
