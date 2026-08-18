"""Streamlit chat UI.

Run:  streamlit run ui/streamlit_app.py
By default it talks to the FastAPI backend at http://127.0.0.1:8000; set
API_BASE_URL to point elsewhere.
"""
from __future__ import annotations

import os
from typing import Any, Optional

import requests
import streamlit as st

API = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/") + "/api/v1"
TIMEOUT = 120

st.set_page_config(page_title="ShopSphere Support Assistant", page_icon="💬", layout="wide")

BADGE_COLOUR = {
    "greeting": "blue", "grounded": "green", "clarify": "orange",
    "refusal": "violet", "escalation": "orange", "handoff_reply": "green",
    "error": "red",
}


# ------------------------------------------------------------------ api helpers

def api_get(path: str, **params: Any) -> dict[str, Any]:
    try:
        r = requests.get(f"{API}{path}", params=params, timeout=TIMEOUT)
        return r.json() if r.ok else {"error": r.text}
    except requests.RequestException as exc:
        return {"error": str(exc)}


def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        r = requests.post(f"{API}{path}", json=payload, timeout=TIMEOUT)
        if not r.ok:
            return {"error": r.json().get("detail", r.text)}
        return r.json()
    except requests.RequestException as exc:
        return {"error": str(exc)}


# ------------------------------------------------------------------ state

def init_state() -> None:
    st.session_state.setdefault("session_id", None)
    st.session_state.setdefault("history", [])       # list[dict]
    st.session_state.setdefault("awaiting_human", False)
    st.session_state.setdefault("customer_id", "")


init_state()
health = api_get("/health")


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.subheader("Backend")
    if health.get("error"):
        st.error(f"API unreachable at {API}\n\n{health['error'][:200]}")
        st.caption("Start it with: uvicorn app.main:app --reload")
    else:
        cfg = health["provider"]["configured"]
        idx = health.get("index", {})
        if cfg.get("llm_available"):
            st.success(f"{cfg['provider']} · {cfg['chat_model']}")
        else:
            st.warning("Offline mode - extractive answers only")
        st.caption(
            f"embeddings: {cfg.get('embedding_model', '?').split('/')[-1]}  \n"
            f"knowledge base: {idx.get('chunks', '?')} chunks "
            f"({idx.get('faq', '?')} FAQ / {idx.get('policy', '?')} policy)  \n"
            f"grounding threshold: {cfg.get('relevance_threshold')}"
        )

    st.subheader("Customer profile")
    customers = api_get("/crm/customers")
    options: list[tuple[str, str]] = [("", "Anonymous (no profile)")]
    if isinstance(customers, list):
        options += [
            (c["customer_id"], f"{c['name']} · {c['membership_tier']} · {c['city']}")
            for c in customers
        ]
    labels = {v: k for k, v in options}
    picked = st.selectbox("Chat as", [label for _, label in options])
    st.session_state.customer_id = labels[picked]

    if st.session_state.customer_id:
        prof = api_get(f"/crm/customers/{st.session_state.customer_id}/profile")
        if not prof.get("error"):
            st.caption("Profile the assistant may use:")
            st.json({k: v for k, v in prof.items() if k != "customer_id"}, expanded=False)

    st.subheader("Session")
    st.caption(f"id: {st.session_state.session_id or '—'}")
    st.caption(f"turns: {len(st.session_state.history)}")
    if st.button("Start new session", use_container_width=True):
        st.session_state.session_id = None
        st.session_state.history = []
        st.session_state.awaiting_human = False
        st.rerun()

    if st.session_state.awaiting_human:
        st.subheader("Human agent takeover")
        st.caption("The graph is suspended at `await_human`. Reply as the agent to resume it.")
        agent_name = st.text_input("Agent name", value="Priya")
        agent_msg = st.text_area("Reply as agent", height=90)
        if st.button("Send as agent", type="primary", use_container_width=True) and agent_msg:
            out = api_post(f"/sessions/{st.session_state.session_id}/agent-reply",
                           {"message": agent_msg, "agent_name": agent_name})
            if out.get("error"):
                st.error(out["error"])
            else:
                st.session_state.history.append({
                    "role": "assistant", "answer": f"**[{out['agent_name']}]** {out['answer']}",
                    "answer_type": "handoff_reply", "message_id": out.get("message_id"),
                })
                st.session_state.awaiting_human = False
                st.rerun()

    with st.expander("Analytics"):
        a = api_get("/analytics")
        if a.get("error"):
            st.caption("unavailable")
        else:
            c1, c2 = st.columns(2)
            c1.metric("Sessions", a["sessions"])
            c2.metric("Messages", a["messages"])
            c1.metric("Answered from KB", f"{a['grounded_rate'] * 100:.0f}%")
            c2.metric("Escalated", f"{a['escalation_rate'] * 100:.0f}%")
            c1.metric("👍", a["thumbs_up"])
            c2.metric("👎", a["thumbs_down"])
            if a.get("intents"):
                st.caption("Intent mix")
                st.bar_chart(a["intents"])
            if a.get("knowledge_gaps"):
                st.caption("Knowledge-base gaps")
                st.dataframe(a["knowledge_gaps"], hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ main

st.title("ShopSphere Support Assistant")
st.caption(
    "Multi-turn, retrieval-grounded customer support. Answers come only from the "
    "FAQ and policy knowledge base; anything else is refused or handed to a human."
)


def render_meta(turn: dict[str, Any]) -> None:
    kind = turn.get("answer_type", "")
    bits = []
    if kind:
        bits.append(f":{BADGE_COLOUR.get(kind, 'gray')}[{kind}]")
    if turn.get("intent"):
        bits.append(f"`{turn['intent']}`")
    if kind == "grounded":
        bits.append(f"grounded · score {turn.get('top_score', 0):.2f}")
    elif kind == "refusal":
        bits.append("not in knowledge base")
    sent = turn.get("sentiment") or {}
    if sent.get("label") and sent["label"] != "neutral":
        bits.append(f"sentiment: {sent['label'].replace('_', ' ')}")
    if sent.get("frustration_level"):
        bits.append(f"frustration {sent['frustration_level']}/3")
    if turn.get("tools_used"):
        bits.append("tools: " + ", ".join(turn["tools_used"]))
    if turn.get("escalation", {}).get("ticket_id"):
        bits.append(f"ticket `{turn['escalation']['ticket_id']}`")
    if turn.get("latency_ms"):
        bits.append(f"{turn['latency_ms']} ms")
    if bits:
        st.markdown(" · ".join(bits))
    if turn.get("path"):
        st.caption("graph path: " + " → ".join(turn["path"]))

    if turn.get("sources"):
        with st.expander(f"Sources ({len(turn['sources'])})"):
            st.dataframe(
                [
                    {"id": s["chunk_id"], "fused": round(s["score"], 3),
                     "dense": round(s["dense_score"], 3), "bm25": round(s["sparse_score"], 2),
                     "source": s["citation"]}
                    for s in turn["sources"]
                ],
                hide_index=True, use_container_width=True,
            )


def feedback_controls(turn: dict[str, Any], key: str) -> None:
    mid = turn.get("message_id")
    if not mid:
        return
    c1, c2, c3 = st.columns([1, 1, 8])
    if c1.button("👍", key=f"up-{key}"):
        api_post("/feedback", {"message_id": mid, "rating": "up"})
        st.toast("Thanks - recorded as helpful")
    if c2.button("👎", key=f"down-{key}"):
        st.session_state[f"show-note-{key}"] = True
    if st.session_state.get(f"show-note-{key}"):
        with c3.form(f"note-{key}", clear_on_submit=True):
            cols = st.columns([3, 2, 1])
            note = cols[0].text_input("What was wrong?", label_visibility="collapsed",
                                      placeholder="What was wrong with this answer?")
            reason = cols[1].selectbox(
                "reason", ["wrong", "incomplete", "not_grounded", "too_long", "off_topic", "other"],
                label_visibility="collapsed",
            )
            if cols[2].form_submit_button("Send"):
                api_post("/feedback", {"message_id": mid, "rating": "down",
                                       "comment": note or None, "reason": reason})
                st.session_state[f"show-note-{key}"] = False
                st.toast("Recorded - this goes to the review queue")


for i, turn in enumerate(st.session_state.history):
    with st.chat_message("user" if turn["role"] == "user" else "assistant"):
        st.markdown(turn.get("answer") or turn.get("content", ""))
        if turn["role"] == "assistant":
            render_meta(turn)
            feedback_controls(turn, str(i))

if prompt := st.chat_input("Ask about an order, refund, shipping, payment or Plus membership…"):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Looking that up in the knowledge base…"):
            out = api_post("/chat", {
                "message": prompt,
                "session_id": st.session_state.session_id,
                "customer_id": st.session_state.customer_id or None,
                "channel": "streamlit",
            })
        if out.get("error"):
            st.error(out["error"])
            st.session_state.history.append(
                {"role": "assistant", "answer": f"Error: {out['error']}", "answer_type": "error"}
            )
        else:
            st.session_state.session_id = out["session_id"]
            st.session_state.awaiting_human = bool(out.get("awaiting_human"))
            st.session_state.history.append({"role": "assistant", **out})
            st.rerun()

if not st.session_state.history:
    st.info(
        "Try: **where is my order?** · **how long do I have to return it?** · "
        "**how much is Plus per year?** · **my app keeps crashing** · "
        "**who won the world cup in 2018?** (out of scope) · "
        "**this is useless, get me a human** (escalation)"
    )
