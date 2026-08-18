"""HTTP contract: auth, chat, sessions, feedback, CRM and admin endpoints."""
from __future__ import annotations

import uuid

import pytest

PREFIX = "/api/v1"


def _unique(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:8]}"


@pytest.fixture(scope="module")
def auth(client):
    """A registered user linked to a mock CRM profile, plus its bearer header."""
    username = _unique("aarti_")
    r = client.post(f"{PREFIX}/auth/register", json={
        "username": username, "email": f"{username}@example.com",
        "password": "Sup3rSecret!", "full_name": "Aarti Sharma",
        "customer_id": "CUST-10001",
    })
    assert r.status_code == 201, r.text
    body = r.json()
    return {"headers": {"Authorization": f"Bearer {body['access_token']}"},
            "user": body["user"], "username": username}


# ------------------------------------------------------------------ health / kb

def test_health_reports_provider_index_and_counts(client):
    body = client.get(f"{PREFIX}/health").json()
    assert body["status"] == "ok"
    assert body["index"]["chunks"] > 50
    assert body["index"]["faq"] >= 30
    assert set(body["counts"]) == {"sessions", "messages", "feedback", "escalations"}


def test_kb_search_exposes_both_score_channels(client):
    body = client.get(f"{PREFIX}/kb/search", params={"q": "restocking fee", "top_k": 3}).json()
    assert body["grounded"] is True
    assert body["results"]
    top = body["results"][0]
    assert {"chunk_id", "score", "dense_score", "sparse_score", "citation"} <= set(top)


def test_graph_endpoint_returns_the_compiled_topology(client):
    body = client.get(f"{PREFIX}/graph").json()
    for node in ("analyze", "retrieve", "generate", "escalate", "await_human", "remember"):
        assert node in body["nodes"]
    assert "mermaid" in body


# ------------------------------------------------------------------ auth

def test_duplicate_registration_is_rejected(client, auth):
    r = client.post(f"{PREFIX}/auth/register", json={
        "username": auth["username"], "email": f"{auth['username']}@example.com",
        "password": "Sup3rSecret!",
    })
    assert r.status_code == 409


def test_registration_validates_the_customer_id(client):
    name = _unique("bad_")
    r = client.post(f"{PREFIX}/auth/register", json={
        "username": name, "email": f"{name}@example.com",
        "password": "Sup3rSecret!", "customer_id": "CUST-99999",
    })
    assert r.status_code == 400


def test_login_and_me(client, auth):
    r = client.post(f"{PREFIX}/auth/login",
                    json={"username": auth["username"], "password": "Sup3rSecret!"})
    assert r.status_code == 200
    token = r.json()["access_token"]
    me = client.get(f"{PREFIX}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.json()["customer_id"] == "CUST-10001"


def test_wrong_password_is_rejected(client, auth):
    r = client.post(f"{PREFIX}/auth/login",
                    json={"username": auth["username"], "password": "wrong-password"})
    assert r.status_code == 401


def test_me_requires_a_token(client):
    assert client.get(f"{PREFIX}/auth/me").status_code == 401


def test_invalid_token_is_rejected(client):
    r = client.get(f"{PREFIX}/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
    assert r.status_code == 401


# ------------------------------------------------------------------ chat

def test_chat_starts_a_session_and_returns_full_metadata(client):
    r = client.post(f"{PREFIX}/chat", json={"message": "hello"})
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"].startswith("ses_")
    assert body["message_id"].startswith("msg_")
    assert body["answer_type"] == "greeting"
    assert body["created_at"]


def test_multi_turn_conversation_over_http(client, auth):
    first = client.post(f"{PREFIX}/chat", headers=auth["headers"],
                        json={"message": "hi"}).json()
    sid = first["session_id"]
    second = client.post(f"{PREFIX}/chat", headers=auth["headers"],
                         json={"message": "where is my order?", "session_id": sid}).json()
    assert second["session_id"] == sid
    assert second["intent"] == "ORDER_TRACKING"
    assert second["turn_count"] == 2
    # Personalised from the linked CRM profile.
    assert "SS-2026-48211" in second["answer"]

    third = client.post(f"{PREFIX}/chat", headers=auth["headers"],
                        json={"message": "and when can I return it?", "session_id": sid}).json()
    assert third["turn_count"] == 3
    assert third["grounded"] is True


def test_grounded_answer_reports_sources_and_score(client):
    body = client.post(f"{PREFIX}/chat",
                       json={"message": "how much is Plus per year?"}).json()
    assert body["answer_type"] == "grounded"
    assert body["sources"]
    assert body["top_score"] >= 0.3
    assert body["path"][0] == "analyze"


def test_out_of_scope_is_refused_over_http(client):
    body = client.post(f"{PREFIX}/chat",
                       json={"message": "what is the capital of France?"}).json()
    assert body["answer_type"] == "refusal"
    assert body["sources"] == []
    assert "paris" not in body["answer"].lower()


def test_frustration_is_surfaced_in_the_response(client):
    body = client.post(f"{PREFIX}/chat", json={
        "message": "this is absolutely ridiculous, worst service ever"}).json()
    assert body["sentiment"]["label"] in {"negative", "very_negative"}
    assert body["sentiment"]["frustration_level"] >= 1


def test_unknown_session_id_is_a_404(client):
    r = client.post(f"{PREFIX}/chat", json={"message": "hi", "session_id": "ses_nope"})
    assert r.status_code == 404


def test_another_users_session_is_forbidden(client, auth):
    owned = client.post(f"{PREFIX}/chat", headers=auth["headers"],
                        json={"message": "hi"}).json()["session_id"]
    # Anonymous caller trying to continue a logged-in user's session.
    assert client.post(f"{PREFIX}/chat",
                       json={"message": "hi", "session_id": owned}).status_code == 403
    assert client.get(f"{PREFIX}/sessions/{owned}").status_code == 403


def test_empty_message_is_rejected(client):
    assert client.post(f"{PREFIX}/chat", json={"message": ""}).status_code == 422


# ------------------------------------------------------------------ escalation

@pytest.fixture(scope="module")
def escalated(client):
    """A session that has been handed to a human agent."""
    sid = client.post(f"{PREFIX}/chat", json={"message": "hi"}).json()["session_id"]
    body = client.post(f"{PREFIX}/chat", json={
        "message": "this is useless, get me a human agent now", "session_id": sid}).json()
    return {"session_id": sid, "body": body}


def test_escalation_returns_a_ticket_and_suspends_the_session(escalated):
    body = escalated["body"]
    assert body["escalated"] is True
    assert body["awaiting_human"] is True
    assert body["escalation"]["ticket_id"].startswith("SS-")
    assert body["escalation"]["priority"] in {"P1", "P2", "P3"}
    assert body["escalation"]["transcript_turns"] >= 1


def test_messages_during_handoff_are_queued_not_answered(client, escalated):
    body = client.post(f"{PREFIX}/chat", json={
        "message": "anyone there?", "session_id": escalated["session_id"]}).json()
    assert body["awaiting_human"] is True
    assert body["escalation"]["ticket_id"] == escalated["body"]["escalation"]["ticket_id"]
    assert "added to ticket" in body["answer"]


def test_escalation_appears_in_the_queue_with_its_transcript(client, escalated):
    ticket = escalated["body"]["escalation"]["ticket_id"]
    listed = client.get(f"{PREFIX}/escalations").json()
    assert any(e["ticket_id"] == ticket for e in listed)
    detail = client.get(f"{PREFIX}/escalations/{ticket}").json()
    assert detail["transcript"], "the human agent must receive the conversation"
    assert detail["reason"] == "explicit_request"


def test_agent_reply_resumes_the_session(client, escalated):
    sid = escalated["session_id"]
    r = client.post(f"{PREFIX}/sessions/{sid}/agent-reply", json={
        "message": "Priya here - I can see your order and I am on it.",
        "agent_name": "Priya"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer_type"] == "handoff_reply"
    assert body["awaiting_human"] is False
    # A second resume must not be possible.
    again = client.post(f"{PREFIX}/sessions/{sid}/agent-reply", json={"message": "again"})
    assert again.status_code == 409


def test_ticket_can_be_resolved(client, escalated):
    ticket = escalated["body"]["escalation"]["ticket_id"]
    r = client.post(f"{PREFIX}/escalations/{ticket}/resolve", params={"note": "done"})
    assert r.json()["status"] == "resolved"
    assert client.get(f"{PREFIX}/escalations/UNKNOWN-1").status_code == 404


# ------------------------------------------------------------------ sessions

def test_session_detail_returns_the_logged_transcript(client, auth):
    sid = client.post(f"{PREFIX}/chat", headers=auth["headers"],
                      json={"message": "what is your return policy?"}).json()["session_id"]
    body = client.get(f"{PREFIX}/sessions/{sid}", headers=auth["headers"]).json()
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["user", "assistant"]
    answer = body["messages"][1]
    # Every logged turn carries its timestamp and analysis metadata.
    assert answer["created_at"] and answer["intent"] and answer["answer_type"]
    assert answer["sources"] is not None


def test_sessions_can_be_listed_and_closed(client, auth):
    sid = client.post(f"{PREFIX}/chat", headers=auth["headers"],
                      json={"message": "hi"}).json()["session_id"]
    listed = client.get(f"{PREFIX}/sessions", headers=auth["headers"]).json()
    assert any(s["id"] == sid for s in listed)
    closed = client.post(f"{PREFIX}/sessions/{sid}/close", headers=auth["headers"]).json()
    assert closed["status"] == "closed"


# ------------------------------------------------------------------ crm

def test_crm_directory_and_profile(client):
    customers = client.get(f"{PREFIX}/crm/customers").json()
    assert len(customers) >= 4
    profile = client.get(f"{PREFIX}/crm/customers/CUST-10001/profile").json()
    assert profile["membership_tier"] == "plus"
    assert profile["active_order_ids"]


def test_crm_orders_have_live_dates_and_allowed_actions(client):
    orders = client.get(f"{PREFIX}/crm/customers/CUST-10001/orders").json()
    assert orders
    order = orders[0]
    assert order["status_label"]
    assert "allowed_actions" in order
    assert order["placed_at"]


def test_crm_order_lookup_is_scoped_to_the_customer(client):
    assert client.get(f"{PREFIX}/crm/orders/SS-2026-48990").status_code == 200
    scoped = client.get(f"{PREFIX}/crm/orders/SS-2026-48990",
                        params={"customer_id": "CUST-10001"})
    assert scoped.status_code == 404


def test_unknown_customer_is_a_404(client):
    assert client.get(f"{PREFIX}/crm/customers/CUST-00000").status_code == 404
