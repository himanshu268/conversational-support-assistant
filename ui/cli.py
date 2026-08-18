"""Terminal chat client.

Two modes:
    python ui/cli.py                      # in-process, no server needed
    python ui/cli.py --api http://127.0.0.1:8000   # against a running API

Commands inside the chat:
    /new            start a fresh session
    /up  /down      rate the last answer (with optional text: /down wrong policy)
    /agent <text>   reply as a human agent (resumes an escalated session)
    /sources        show the sources behind the last answer
    /state          show session state, intent history and the graph path
    /kb <query>     inspect raw retrieval scores
    /quit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console          # noqa: E402
from rich.markdown import Markdown        # noqa: E402
from rich.panel import Panel              # noqa: E402
from rich.table import Table              # noqa: E402

console = Console()

ANSWER_STYLE = {
    "greeting": "cyan", "grounded": "green", "clarify": "yellow",
    "refusal": "magenta", "escalation": "bold yellow", "handoff_reply": "bold green",
    "error": "bold red",
}


class Backend:
    """Common surface over the in-process services and the HTTP API."""

    def __init__(self, api: Optional[str], customer_id: Optional[str]) -> None:
        self.api = api.rstrip("/") if api else None
        self.customer_id = customer_id
        self.session_id: Optional[str] = None
        if self.api:
            import requests

            self._http = requests.Session()
        else:
            import logging

            logging.basicConfig(level=logging.WARNING)
            from app.db import SessionLocal, init_db

            init_db()
            self._db = SessionLocal()

    # -------------------------------------------------------------- helpers
    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        r = self._http.post(f"{self.api}/api/v1{path}", json=payload, timeout=120)
        if r.status_code >= 400:
            return {"error": r.json().get("detail", r.text)}
        return r.json()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        r = self._http.get(f"{self.api}/api/v1{path}", params=params or {}, timeout=60)
        return r.json() if r.status_code < 400 else {"error": r.text}

    # -------------------------------------------------------------- actions
    def chat(self, message: str) -> dict[str, Any]:
        if self.api:
            out = self._post("/chat", {"message": message, "session_id": self.session_id,
                                       "customer_id": self.customer_id})
        else:
            from app.services import chat_service

            out = chat_service.handle_message(
                self._db, message=message, session_id=self.session_id,
                user=None, customer_id=self.customer_id, channel="cli",
            )
        if out.get("session_id"):
            self.session_id = out["session_id"]
        return out

    def feedback(self, message_id: str, rating: str, comment: str = "") -> dict[str, Any]:
        payload = {"message_id": message_id, "rating": rating,
                   "comment": comment or None, "reason": "other" if rating == "down" else None}
        if self.api:
            return self._post("/feedback", payload)
        from app.services import feedback_service

        row = feedback_service.submit_feedback(
            self._db, message_id=message_id, rating=rating,
            comment=comment or None, reason=payload["reason"],
        )
        return {"id": row.id, "rating": row.rating, "review_status": row.review_status}

    def agent_reply(self, message: str, agent_name: str = "Support agent") -> dict[str, Any]:
        if not self.session_id:
            return {"error": "no active session"}
        if self.api:
            return self._post(f"/sessions/{self.session_id}/agent-reply",
                              {"message": message, "agent_name": agent_name})
        from app.services import chat_service

        try:
            return chat_service.deliver_agent_reply(
                self._db, session_id=self.session_id,
                agent_message=message, agent_name=agent_name,
            )
        except ValueError as exc:
            return {"error": str(exc)}

    def state(self) -> dict[str, Any]:
        if not self.session_id:
            return {"error": "no active session"}
        if self.api:
            return self._get(f"/sessions/{self.session_id}")
        from app.services import chat_service

        detail = chat_service.get_session_detail(
            self._db, session_id=self.session_id, user=None
        )
        detail["messages"] = [
            {"role": m.role, "content": m.content, "intent": m.intent,
             "sentiment": m.sentiment, "answer_type": m.answer_type}
            for m in detail["messages"]
        ]
        return detail

    def kb(self, query: str) -> dict[str, Any]:
        if self.api:
            return self._get("/kb/search", {"q": query, "top_k": 5})
        from app.rag.retriever import get_retriever

        r = get_retriever()
        results = r.retrieve(query, top_k=5)
        return {"query": query, "grounded": r.is_grounded(results),
                "top_score": r.top_score(results),
                "results": [x.as_source() for x in results]}

    def health(self) -> dict[str, Any]:
        if self.api:
            return self._get("/health")
        from app.config import get_settings
        from app.rag.retriever import get_retriever

        return {"provider": {"configured": get_settings().describe()},
                "index": get_retriever().stats()}


# ------------------------------------------------------------------ rendering

def render(result: dict[str, Any]) -> None:
    if result.get("error"):
        console.print(f"[bold red]error:[/] {result['error']}")
        return

    kind = result.get("answer_type", "grounded")
    style = ANSWER_STYLE.get(kind, "white")
    console.print(Panel(Markdown(result.get("answer", "")),
                        title=f"Aria · {kind}", border_style=style, title_align="left"))

    bits = []
    if result.get("intent"):
        bits.append(f"intent={result['intent']}")
    if result.get("answer_type") == "grounded":
        bits.append(f"grounded={result.get('grounded')} score={result.get('top_score', 0):.2f}")
    sent = result.get("sentiment") or {}
    if sent.get("label") and sent["label"] != "neutral":
        bits.append(f"sentiment={sent['label']}(f{sent.get('frustration_level', 0)})")
    if result.get("tools_used"):
        bits.append("tools=" + ",".join(result["tools_used"]))
    if result.get("escalation"):
        bits.append(f"ticket={result['escalation'].get('ticket_id')}")
    if result.get("latency_ms"):
        bits.append(f"{result['latency_ms']}ms")
    if result.get("path"):
        bits.append("path=" + "→".join(result["path"]))
    if bits:
        console.print("[dim]" + "  ".join(bits) + "[/dim]")

    if result.get("sources"):
        table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2, 0, 0))
        table.add_column("id", style="cyan"); table.add_column("score")
        table.add_column("source", overflow="fold")
        for s in result["sources"]:
            table.add_row(s["chunk_id"], f"{s['score']:.2f}", s["citation"])
        console.print(table)
    if result.get("awaiting_human"):
        console.print("[bold yellow]Session suspended awaiting a human agent. "
                      "Use /agent <message> to resume it.[/bold yellow]")


def main() -> int:
    parser = argparse.ArgumentParser(description="ShopSphere support assistant - terminal client")
    parser.add_argument("--api", help="base URL of a running API (default: run in-process)")
    parser.add_argument("--customer", help="mock CRM customer id, e.g. CUST-10001")
    args = parser.parse_args()

    backend = Backend(args.api, args.customer)
    health = backend.health()
    cfg = (health.get("provider") or {}).get("configured", {})
    idx = health.get("index", {})
    console.print(Panel.fit(
        f"[bold]ShopSphere Support Assistant[/bold]\n"
        f"mode: {'HTTP ' + backend.api if backend.api else 'in-process'}\n"
        f"provider: {cfg.get('provider', '?')}"
        + (f" · {cfg.get('chat_model')}" if cfg.get("llm_available") else " (extractive fallback)")
        + f"\nknowledge base: {idx.get('chunks', '?')} chunks "
          f"({idx.get('faq', '?')} FAQ, {idx.get('policy', '?')} policy)\n"
        f"customer: {args.customer or 'anonymous'}\n"
        f"[dim]/new /up /down /agent /sources /state /kb /quit[/dim]",
        border_style="blue"))

    last: dict[str, Any] = {}
    while True:
        try:
            text = console.input("\n[bold cyan]you[/bold cyan] › ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nbye")
            return 0
        if not text:
            continue

        if text in {"/quit", "/exit", "/q"}:
            console.print("bye")
            return 0
        if text == "/new":
            backend.session_id = None
            last = {}
            console.print("[dim]new session[/dim]")
            continue
        if text.startswith(("/up", "/down")):
            if not last.get("message_id"):
                console.print("[yellow]nothing to rate yet[/yellow]")
                continue
            rating = "up" if text.startswith("/up") else "down"
            comment = text.split(" ", 1)[1] if " " in text else ""
            out = backend.feedback(last["message_id"], rating, comment)
            console.print(f"[dim]feedback recorded: {out.get('rating')} "
                          f"({out.get('review_status')})[/dim]")
            continue
        if text.startswith("/agent"):
            msg = text.split(" ", 1)[1] if " " in text else "A human agent has joined."
            render(backend.agent_reply(msg, "Priya"))
            continue
        if text == "/sources":
            if not last.get("sources"):
                console.print("[yellow]no sources on the last answer[/yellow]")
                continue
            for s in last["sources"]:
                console.print(f"[cyan]{s['chunk_id']}[/cyan] {s['citation']} "
                              f"[dim](fused {s['score']:.2f} · dense {s['dense_score']:.2f} "
                              f"· bm25 {s['sparse_score']:.1f})[/dim]")
            continue
        if text == "/state":
            st = backend.state()
            if st.get("error"):
                console.print(f"[yellow]{st['error']}[/yellow]")
                continue
            console.print(f"[dim]session={st.get('id')} status={st.get('status')} "
                          f"turns={st.get('turn_count')} escalated={st.get('escalated')} "
                          f"awaiting_human={st.get('awaiting_human')}[/dim]")
            if st.get("summary"):
                console.print(Panel(st["summary"], title="running memory summary",
                                    border_style="dim"))
            for m in st.get("messages", []):
                role = m["role"] if isinstance(m, dict) else m.role
                content = m["content"] if isinstance(m, dict) else m.content
                intent = (m.get("intent") if isinstance(m, dict) else m.intent) or "-"
                console.print(f"  [dim]{role:9} {intent:20}[/dim] {content[:80]}")
            continue
        if text.startswith("/kb"):
            q = text.split(" ", 1)[1] if " " in text else ""
            if not q:
                console.print("[yellow]usage: /kb <query>[/yellow]")
                continue
            out = backend.kb(q)
            console.print(f"[dim]grounded={out.get('grounded')} "
                          f"top_score={out.get('top_score', 0):.3f}[/dim]")
            for s in out.get("results", []):
                console.print(f"  [cyan]{s['chunk_id']:20}[/cyan] {s['score']:.3f} "
                              f"[dim]{s['citation'][:80]}[/dim]")
            continue

        with console.status("[dim]thinking…[/dim]"):
            last = backend.chat(text)
        render(last)


if __name__ == "__main__":
    sys.exit(main())
