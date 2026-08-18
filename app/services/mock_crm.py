"""Mock customer-profile / order API.

Stands in for a real CRM+OMS. It is deliberately a *service* with a REST surface
(see app/api/routes_crm.py) rather than data inlined into the agent, so the
agent's tools do a real lookup against an external-shaped contract.

Day offsets in the fixture are resolved to live timestamps on load, so the demo
never shows stale ETAs.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Optional

from app.config import get_settings

settings = get_settings()
FIXTURE = settings.data_dir / "mock" / "customers.json"

ORDER_ID_RE = re.compile(r"\bSS[-\s]?20\d\d[-\s]?\d{4,6}\b", re.I)
RETURN_ID_RE = re.compile(r"\bRET[-\s]?\d{4,6}\b", re.I)

STATUS_LABELS = {
    "processing": "Processing - not yet packed",
    "packed": "Packed at warehouse, awaiting carrier pickup",
    "in_transit": "In transit",
    "out_for_delivery": "Out for delivery",
    "delivered": "Delivered",
    "delayed": "Delayed in transit",
    "customs_clearance": "Held in customs clearance",
    "delivered_disputed": "Marked delivered - dispute under investigation",
    "cancelled": "Cancelled",
}

# What the customer can still do, given the order state. Keeps policy and
# per-order reality in one place instead of letting the LLM guess.
ALLOWED_ACTIONS = {
    "processing": ["cancel", "edit_address", "change_payment"],
    "packed": ["cancel_blocked", "self_pickup"],
    "in_transit": ["refuse_on_delivery", "reschedule"],
    "out_for_delivery": ["refuse_on_delivery"],
    "delayed": ["reschedule", "raise_delay_complaint"],
    "customs_clearance": ["pay_duty", "raise_delay_complaint"],
    "delivered": ["return", "replace", "report_issue"],
    "delivered_disputed": ["track_dispute"],
    "cancelled": [],
}


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _resolve_dates(order: dict[str, Any], now: datetime) -> dict[str, Any]:
    """Turn *_days_ago / *_in_days offsets into absolute timestamps."""
    o = dict(order)
    if (d := o.pop("placed_days_ago", None)) is not None:
        o["placed_at"] = _iso(now - timedelta(days=d))
        o["placed_days_ago"] = d
    if (d := o.pop("delivered_days_ago", None)) is not None:
        o["delivered_at"] = _iso(now - timedelta(days=d))
        o["delivered_days_ago"] = d
        o["return_window_closes_at"] = _iso(
            now - timedelta(days=d) + timedelta(days=o.get("returnable_until_days", 30))
        )
    if (d := o.pop("eta_in_days", None)) is not None:
        o["eta_date"] = _iso(now + timedelta(days=d))
        o["eta_in_days"] = d
    if (h := o.pop("last_scan_hours_ago", None)) is not None:
        o["last_scan_at"] = _iso(now - timedelta(hours=h))
        o["last_scan_hours_ago"] = h
    o["status_label"] = STATUS_LABELS.get(o.get("status", ""), o.get("status", "unknown"))
    o["allowed_actions"] = ALLOWED_ACTIONS.get(o.get("status", ""), [])
    return o


def _resolve_return(ret: dict[str, Any], now: datetime) -> dict[str, Any]:
    r = dict(ret)
    if (d := r.pop("initiated_days_ago", None)) is not None:
        r["initiated_at"] = _iso(now - timedelta(days=d))
        r["initiated_days_ago"] = d
    if (d := r.pop("expected_in_days", None)) is not None:
        r["refund_expected_by"] = _iso(now + timedelta(days=d))
        r["refund_expected_in_days"] = d
    return r


@lru_cache(maxsize=1)
def _raw() -> dict[str, Any]:
    if not FIXTURE.exists():
        return {"customers": []}
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _customers() -> list[dict[str, Any]]:
    """Fixture with all offsets resolved against the current time."""
    now = datetime.now(timezone.utc)
    out = []
    for c in _raw().get("customers", []):
        cust = {k: v for k, v in c.items() if k not in {"orders", "returns"}}
        cust["orders"] = [_resolve_dates(o, now) for o in c.get("orders", [])]
        cust["returns"] = [_resolve_return(r, now) for r in c.get("returns", [])]
        out.append(cust)
    return out


class CustomerNotFound(LookupError):
    pass


class OrderNotFound(LookupError):
    pass


# ------------------------------------------------------------------ public API

def list_customers() -> list[dict[str, Any]]:
    """Directory view - no order detail."""
    return [
        {
            "customer_id": c["customer_id"], "name": c["name"], "email": c["email"],
            "city": c["city"], "membership_tier": c["membership"]["tier"],
            "lifetime_orders": c["lifetime_orders"], "orders": len(c["orders"]),
        }
        for c in _customers()
    ]


def get_customer(customer_id: str) -> dict[str, Any]:
    for c in _customers():
        if c["customer_id"].lower() == (customer_id or "").lower():
            return c
    raise CustomerNotFound(f"No customer {customer_id!r}")


def find_customer_by_contact(value: str) -> Optional[dict[str, Any]]:
    v = (value or "").strip().lower()
    if not v:
        return None
    for c in _customers():
        if v in {c["email"].lower(), c["phone"].lower(), c["customer_id"].lower()}:
            return c
    return None


def profile_summary(customer_id: str) -> dict[str, Any]:
    """Compact profile the agent can safely put in a prompt (no PII dump)."""
    c = get_customer(customer_id)
    active = [o for o in c["orders"] if o["status"] not in {"delivered", "cancelled"}]
    return {
        "customer_id": c["customer_id"],
        "first_name": c["name"].split()[0],
        "city": c["city"],
        "membership_tier": c["membership"]["tier"],
        "membership_plan": c["membership"]["plan"],
        "membership_renews_in_days": c["membership"]["renews_in_days"],
        "support_tier": c["support_tier"],
        "loyalty_points": c["loyalty_points"],
        "lifetime_orders": c["lifetime_orders"],
        "active_order_count": len(active),
        "active_order_ids": [o["order_id"] for o in active],
        "open_return_count": len(c["returns"]),
        "open_tickets": c["open_tickets"],
    }


def get_order(order_id: str, customer_id: Optional[str] = None) -> dict[str, Any]:
    """Look up one order, optionally scoped to a customer (authorisation check)."""
    wanted = normalise_order_id(order_id)
    pool = [get_customer(customer_id)] if customer_id else _customers()
    for c in pool:
        for o in c["orders"]:
            if o["order_id"].upper() == wanted:
                return {**o, "customer_id": c["customer_id"], "customer_name": c["name"]}
    raise OrderNotFound(f"No order {order_id!r}")


def list_orders(customer_id: str) -> list[dict[str, Any]]:
    return get_customer(customer_id)["orders"]


def latest_order(customer_id: str) -> Optional[dict[str, Any]]:
    """Most recently placed order - what "where is my order?" usually means."""
    orders = list_orders(customer_id)
    if not orders:
        return None
    return min(orders, key=lambda o: o.get("placed_days_ago", 9999))


def list_returns(customer_id: str) -> list[dict[str, Any]]:
    return get_customer(customer_id)["returns"]


def normalise_order_id(text: str) -> str:
    """'ss 2026 48211' / 'SS-2026-48211' -> 'SS-2026-48211'."""
    digits = re.sub(r"[^0-9]", "", text or "")
    if len(digits) >= 8:
        return f"SS-{digits[:4]}-{digits[4:]}".upper()
    return (text or "").strip().upper()


def extract_order_id(text: str) -> Optional[str]:
    """Pull an order id out of free-form chat text."""
    if m := ORDER_ID_RE.search(text or ""):
        return normalise_order_id(m.group(0))
    # Bare number that looks like the numeric tail of an order id.
    if m := re.search(r"\b(20\d{2}[-\s]?\d{5})\b", text or ""):
        return normalise_order_id(m.group(1))
    return None


def extract_return_id(text: str) -> Optional[str]:
    if m := RETURN_ID_RE.search(text or ""):
        return re.sub(r"[-\s]", "-", m.group(0).upper()).replace("RET", "RET-").replace("--", "-")
    return None
