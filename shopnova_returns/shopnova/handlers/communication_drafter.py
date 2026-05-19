"""
Communication drafter. LLM personalizes customer + seller messages at every
transition. Mock mode uses string substitution; real mode uses Haiku.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from ..integrations import llm


def draft(template: str, context: dict[str, Any]) -> tuple[str, Decimal, str]:
    """Returns (message_text, cost_inr, mode)."""
    call = llm.draft_customer_message(template=template, context=context)
    return call.text, call.cost_inr, call.mode
