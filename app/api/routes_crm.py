"""Mock customer-profile API.

Exposed over HTTP as well as in-process so the personalisation path is a real
integration against an external-shaped contract, and is testable on its own.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.services import mock_crm

router = APIRouter(prefix="/crm", tags=["customer profile (mock)"])


@router.get("/customers")
def list_customers() -> list[dict]:
    """Demo customer directory. Use one of these `customer_id`s to personalise chat."""
    return mock_crm.list_customers()


@router.get("/customers/{customer_id}")
def get_customer(customer_id: str) -> dict:
    try:
        return mock_crm.get_customer(customer_id)
    except mock_crm.CustomerNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown customer {customer_id}")


@router.get("/customers/{customer_id}/profile")
def get_profile(customer_id: str) -> dict:
    """Compact profile - the exact view the assistant is allowed to use."""
    try:
        return mock_crm.profile_summary(customer_id)
    except mock_crm.CustomerNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown customer {customer_id}")


@router.get("/customers/{customer_id}/orders")
def list_orders(customer_id: str) -> list[dict]:
    try:
        return mock_crm.list_orders(customer_id)
    except mock_crm.CustomerNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown customer {customer_id}")


@router.get("/customers/{customer_id}/returns")
def list_returns(customer_id: str) -> list[dict]:
    try:
        return mock_crm.list_returns(customer_id)
    except mock_crm.CustomerNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown customer {customer_id}")


@router.get("/orders/{order_id}")
def get_order(order_id: str, customer_id: str | None = None) -> dict:
    try:
        return mock_crm.get_order(order_id, customer_id=customer_id)
    except (mock_crm.OrderNotFound, mock_crm.CustomerNotFound):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown order {order_id}")
