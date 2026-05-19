"""
Mock notifications. Production would route through SES (email), Kaleyra (SMS),
WhatsApp Business API. Here we just log what would have been sent.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DeliveryReceipt:
    channel: str
    recipient: str
    success: bool


def send_customer_message(customer_id: str, message: str, channel: str = "email") -> DeliveryReceipt:
    return DeliveryReceipt(channel=channel, recipient=f"customer:{customer_id}", success=True)


def notify_seller(seller_id: str, message: str) -> DeliveryReceipt:
    return DeliveryReceipt(channel="seller_portal", recipient=f"seller:{seller_id}", success=True)
