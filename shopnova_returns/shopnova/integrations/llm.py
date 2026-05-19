"""
LLM client wrapper.

Surgical, narrow LLM use. Two models are wired:
- Claude Haiku for cheap, single-token classification
- Claude Sonnet for vision-based photo extraction and message drafting

Either runs in REAL mode (using anthropic SDK) or MOCK mode (deterministic,
keyword-driven). Mock mode lets the prototype run without an API key.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from decimal import Decimal
from typing import Any


def _use_real_llm() -> bool:
    """Real LLM only when the env flag is set AND a key is configured."""
    return (
        os.environ.get("USE_REAL_LLM", "").lower() in {"1", "true", "yes"}
        and bool(os.environ.get("ANTHROPIC_API_KEY"))
    )


@dataclass
class LLMCall:
    """One LLM invocation. Returns text + cost + metadata."""

    text: str
    input_tokens: int
    output_tokens: int
    cost_inr: Decimal
    model: str
    mode: str  # "real" or "mock"


# ---------------------------------------------------------------------------
# Pricing (rough INR-equivalents at ~₹83/USD; matches the case-study figures)
# ---------------------------------------------------------------------------

_PRICING_INR_PER_1K = {
    "claude-haiku-4-5-20251001": {"input": Decimal("0.07"), "output": Decimal("0.35")},
    "claude-sonnet-4-6": {"input": Decimal("0.25"), "output": Decimal("1.25")},
}


def _estimate_cost_inr(model: str, input_tokens: int, output_tokens: int) -> Decimal:
    p = _PRICING_INR_PER_1K.get(model, {"input": Decimal("0.10"), "output": Decimal("0.50")})
    return (
        p["input"] * Decimal(input_tokens) / Decimal(1000)
        + p["output"] * Decimal(output_tokens) / Decimal(1000)
    ).quantize(Decimal("0.0001"))


# ---------------------------------------------------------------------------
# Real Anthropic call
# ---------------------------------------------------------------------------


def _call_real(
    model: str,
    system_prompt: str,
    user_messages: list[dict[str, Any]],
    max_tokens: int,
) -> LLMCall:
    """Make a real Anthropic SDK call. Imported lazily so mock mode has no dep."""
    from anthropic import Anthropic  # type: ignore

    client = Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=user_messages,
    )
    text = ""
    for block in response.content:
        if getattr(block, "type", None) == "text":
            text += block.text
    return LLMCall(
        text=text.strip(),
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cost_inr=_estimate_cost_inr(
            model, response.usage.input_tokens, response.usage.output_tokens
        ),
        model=model,
        mode="real",
    )


# ---------------------------------------------------------------------------
# Deterministic mocks
# ---------------------------------------------------------------------------


_CATEGORY_KEYWORDS: list[tuple[str, list[str]]] = [
    # ordered: more specific first
    ("E", ["damaged in transit", "package crushed", "box was crushed", "broken in shipping", "crushed", "arrived broken"]),
    ("C", ["wrong item", "wrong product", "different item", "received the wrong", "not what i ordered"]),
    ("D", ["not as described", "different color", "different material", "ordered black", "advertised", "misrepresented"]),
    ("B", ["broken", "cracked", "defect", "stitching", "fading", "fell off", "tore", "torn", "stained", "scratched", "quality"]),
    ("A", ["too tight", "too loose", "too small", "too big", "doesn't fit", "size", "fit", "kurta", "shirt is tight"]),
    ("G", ["late delivery", "no longer need", "event is over", "missed the date"]),
    ("F", ["changed my mind", "change of mind", "don't like", "no longer want", "decided", "preference"]),
]

_CATEGORY_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _mock_classify(customer_text: str) -> str:
    """Keyword-driven mock classifier. Returns a single letter A-H."""
    text = customer_text.lower()
    for letter, keywords in _CATEGORY_KEYWORDS:
        if any(kw in text for kw in keywords):
            return letter
    return "H"  # OTHER


def _seeded_random(seed: str, lo: float = 0.0, hi: float = 1.0) -> float:
    """Deterministic pseudo-random in [lo, hi] from a string seed."""
    h = int(hashlib.md5(seed.encode()).hexdigest(), 16)
    frac = (h % 10_000) / 10_000.0
    return lo + frac * (hi - lo)


def _mock_validate_photo(photo_url: str, expected_category: str) -> dict[str, Any]:
    """Deterministic mock of vision analysis. Different URLs give different evidence."""
    seed = f"{photo_url}|{expected_category}"
    r = _seeded_random(seed)

    # ~70% of mock photos return clear+visible evidence
    if r < 0.70:
        return {
            "photo_url": photo_url,
            "photo_quality": "clear",
            "item_visible": True,
            "issue_visible": True,
            "issue_type": {
                "QUALITY_DEFECT": "torn",
                "WRONG_ITEM": "wrong_color",
                "DAMAGED_IN_TRANSIT": "broken",
                "NOT_AS_DESCRIBED": "wrong_color",
            }.get(expected_category, "other"),
            "issue_severity": "moderate" if r < 0.35 else "severe",
            "tampering_signs": False,
            "confidence": 0.88,
            "description": f"Clear photo showing {expected_category.lower().replace('_', ' ')} issue",
        }
    # ~20% return blurry
    if r < 0.90:
        return {
            "photo_url": photo_url,
            "photo_quality": "blurry",
            "item_visible": True,
            "issue_visible": False,
            "issue_type": None,
            "issue_severity": None,
            "tampering_signs": False,
            "confidence": 0.35,
            "description": "Blurry photo; issue not clearly visible",
        }
    # ~10% return unusable
    return {
        "photo_url": photo_url,
        "photo_quality": "unusable",
        "item_visible": False,
        "issue_visible": False,
        "issue_type": None,
        "issue_severity": None,
        "tampering_signs": False,
        "confidence": 0.10,
        "description": "Photo too dark to assess",
    }


def _mock_draft_message(template: str, context: dict[str, Any]) -> str:
    """Mock LLM-drafted customer/seller message. Lightweight string substitution."""
    templates = {
        "approved_pickup": (
            "Hi {customer_name}, your return for {item_sku} has been approved. "
            "We've scheduled a pickup for {pickup_date}. You'll receive a refund of "
            "₹{refund_amount} to your original payment method within 2 business days "
            "of pickup. Thanks for shopping with ShopNova."
        ),
        "rejected": (
            "Hi {customer_name}, we're unable to process your return for {item_sku}. "
            "Reason: {reason}. If you believe this is in error, please reply and our "
            "team will review."
        ),
        "manual_review": (
            "Hi {customer_name}, your return for {item_sku} needs a quick review by "
            "our team. We'll be back to you within 4 hours."
        ),
        "refund_completed": (
            "Hi {customer_name}, your refund of ₹{refund_amount} for {item_sku} has "
            "been processed. It should reflect in your account within 2-3 business "
            "days. Thanks for your patience."
        ),
        "seller_return_filed": (
            "Seller notice: A return has been filed for {item_sku} (order {order_id}). "
            "Reason: {category}. Decision: {decision}."
        ),
    }
    text = templates.get(template, "Notification: {note}")
    # Forgiving format — fill what we have, leave the rest blank
    safe_context = {**{k: "" for k in ["customer_name", "item_sku", "pickup_date",
                                       "refund_amount", "reason", "order_id",
                                       "category", "decision", "note"]}, **context}
    return text.format(**safe_context)


# ---------------------------------------------------------------------------
# Public functions used by handlers
# ---------------------------------------------------------------------------


def classify_return_category(customer_text: str, item_category: str, n_photos: int) -> LLMCall:
    """
    Classifier handler entry point.

    Real mode: Haiku, max_tokens=1, returns a single letter.
    Mock mode: keyword-driven, returns the same letters.
    """
    model = "claude-haiku-4-5-20251001"
    system_prompt = (
        "You are a return-reason classifier for an e-commerce marketplace.\n"
        "Output ONLY one letter:\n"
        "A=SIZE_FIT B=QUALITY_DEFECT C=WRONG_ITEM D=NOT_AS_DESCRIBED "
        "E=DAMAGED_IN_TRANSIT F=CHANGE_OF_MIND G=LATE_DELIVERY H=OTHER"
    )
    user_message = (
        f"Item category: {item_category}\n"
        f'Customer reason: "{customer_text}"\n'
        f"Photos attached: {n_photos}\n"
        f"Output the single letter."
    )

    if _use_real_llm():
        return _call_real(
            model=model,
            system_prompt=system_prompt,
            user_messages=[{"role": "user", "content": user_message}],
            max_tokens=1,
        )

    # Mock path
    letter = _mock_classify(customer_text)
    if letter not in _CATEGORY_LETTERS:
        letter = "H"
    # Estimate cost roughly equivalent to a real Haiku call
    return LLMCall(
        text=letter,
        input_tokens=180,
        output_tokens=1,
        cost_inr=_estimate_cost_inr(model, 180, 1),
        model=model,
        mode="mock",
    )


def validate_photos(photo_urls: list[str], expected_category: str) -> LLMCall:
    """
    Photo validator entry point.

    Real mode: Sonnet vision call with structured-JSON instructions.
    Mock mode: deterministic per-URL evidence shape.

    Returns LLMCall whose .text is JSON-encoded list of PhotoEvidence dicts.
    """
    model = "claude-sonnet-4-6"

    if _use_real_llm() and photo_urls:
        system_prompt = (
            "You are a quality inspector reviewing return photos. For each photo,"
            " return a JSON array of objects with keys: photo_url, photo_quality,"
            " item_visible, issue_visible, issue_type, issue_severity,"
            " tampering_signs, confidence, description. Output strict JSON only."
        )
        # Real-mode prompt sends URLs as text (vision blocks omitted for prototype simplicity)
        user_text = (
            f"Expected category: {expected_category}\n"
            f"Photos to analyze (return one object per URL):\n"
            + "\n".join(f"- {u}" for u in photo_urls)
        )
        return _call_real(
            model=model,
            system_prompt=system_prompt,
            user_messages=[{"role": "user", "content": user_text}],
            max_tokens=1500,
        )

    # Mock path
    photo_data = [_mock_validate_photo(u, expected_category) for u in photo_urls]
    text = json.dumps(photo_data)
    input_tokens = 400 + 200 * len(photo_urls)
    output_tokens = 100 * len(photo_urls)
    return LLMCall(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_inr=_estimate_cost_inr(model, input_tokens, output_tokens),
        model=model,
        mode="mock",
    )


def draft_customer_message(template: str, context: dict[str, Any]) -> LLMCall:
    """
    Communication drafter entry point.

    Real mode: Haiku call with template + variables; the model personalizes tone.
    Mock mode: string substitution.
    """
    model = "claude-haiku-4-5-20251001"

    if _use_real_llm():
        system_prompt = (
            "You draft brief, warm, professional customer-service messages for"
            " ShopNova, an Indian e-commerce marketplace. Keep it under 60 words."
            " Use ₹ for currency. Never invent facts."
        )
        user_text = (
            f"Template: {template}\nContext: {json.dumps(context)}\n"
            f"Draft the message."
        )
        return _call_real(
            model=model,
            system_prompt=system_prompt,
            user_messages=[{"role": "user", "content": user_text}],
            max_tokens=200,
        )

    # Mock path
    text = _mock_draft_message(template, context)
    input_tokens = 250
    output_tokens = max(40, len(text) // 4)
    return LLMCall(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_inr=_estimate_cost_inr(model, input_tokens, output_tokens),
        model=model,
        mode="mock",
    )
