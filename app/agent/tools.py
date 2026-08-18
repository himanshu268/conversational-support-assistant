"""Agent tools: real lookups against the mock CRM/OMS.

These are LangChain `@tool` objects so they are individually testable, traceable
and reusable. The graph invokes them from a deterministic node rather than
letting the model free-form tool-call, because the trigger (an order id in the
message, or a tracking intent plus a known customer) is unambiguous - and a
deterministic path also keeps the offline, no-API-key mode fully functional.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from langchain.tools import tool

from app.services import mock_crm

logger = logging.getLogger(__name__)


def _order_view(order: dict[str, Any]) -> dict[str, Any]:
    """Only the fields an answer may cite - keeps PII out of the prompt."""
    keys = (
        "order_id", "status", "status_label", "placed_at", "eta_date", "eta_in_days",
        "delivered_at", "delivered_days_ago", "carrier", "awb", "last_scan",
        "last_scan_hours_ago", "shipping_speed", "payment_method", "total",
        "allowed_actions", "returnable_until_days", "return_window_closes_at",
        "dispute",
    )
    view = {k: order[k] for k in keys if k in order and order[k] is not None}
    view["items"] = [
        {"name": i["name"], "qty": i["qty"]} for i in order.get("items", [])
    ]
    return view


@tool("lookup_order", parse_docstring=False)
def lookup_order(order_id: str, customer_id: Optional[str] = None) -> dict[str, Any]:
    """Fetch live status, ETA, carrier and allowed actions for one order id.

    Scoped to customer_id when provided, so one customer cannot read another's order.
    """
    try:
        order = mock_crm.get_order(order_id, customer_id=customer_id)
    except mock_crm.OrderNotFound:
        return {"found": False, "order_id": mock_crm.normalise_order_id(order_id),
                "error": "order_not_found"}
    except mock_crm.CustomerNotFound:
        return {"found": False, "order_id": order_id, "error": "customer_not_found"}
    return {"found": True, "order": _order_view(order)}


@tool("lookup_latest_order", parse_docstring=False)
def lookup_latest_order(customer_id: str) -> dict[str, Any]:
    """Fetch the customer's most recent order - what 'where is my order?' means."""
    try:
        order = mock_crm.latest_order(customer_id)
    except mock_crm.CustomerNotFound:
        return {"found": False, "error": "customer_not_found"}
    if order is None:
        return {"found": False, "error": "no_orders"}
    return {"found": True, "order": _order_view(order)}


@tool("list_customer_orders", parse_docstring=False)
def list_customer_orders(customer_id: str) -> dict[str, Any]:
    """List all orders for a customer, newest first, as compact summaries."""
    try:
        orders = mock_crm.list_orders(customer_id)
    except mock_crm.CustomerNotFound:
        return {"found": False, "error": "customer_not_found"}
    ordered = sorted(orders, key=lambda o: o.get("placed_days_ago", 9999))
    return {
        "found": True,
        "count": len(ordered),
        "orders": [
            {
                "order_id": o["order_id"], "status_label": o["status_label"],
                "placed_at": o.get("placed_at"), "eta_date": o.get("eta_date"),
                "items": [i["name"] for i in o.get("items", [])],
            }
            for o in ordered
        ],
    }


@tool("check_refund_status", parse_docstring=False)
def check_refund_status(customer_id: str, return_id: Optional[str] = None) -> dict[str, Any]:
    """Status and expected date of the customer's open return/refund requests."""
    try:
        returns = mock_crm.list_returns(customer_id)
    except mock_crm.CustomerNotFound:
        return {"found": False, "error": "customer_not_found"}
    if return_id:
        returns = [r for r in returns if r["return_id"].upper() == return_id.upper()]
    if not returns:
        return {"found": False, "error": "no_open_returns"}
    return {"found": True, "count": len(returns), "returns": returns}


@tool("get_customer_profile", parse_docstring=False)
def get_customer_profile(customer_id: str) -> dict[str, Any]:
    """Membership tier, city, loyalty points and open-order counts for personalisation."""
    try:
        return {"found": True, "profile": mock_crm.profile_summary(customer_id)}
    except mock_crm.CustomerNotFound:
        return {"found": False, "error": "customer_not_found"}


ALL_TOOLS = [
    lookup_order,
    lookup_latest_order,
    list_customer_orders,
    check_refund_status,
    get_customer_profile,
]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
