import os, tempfile, json
from pathlib import Path
tmp = tempfile.mkdtemp()
os.environ.update({"DB_PATH": str(Path(tmp)/"a.db"), "CHECKPOINT_DB_PATH": str(Path(tmp)/"b.db"),
                   "INDEX_DIR": str(Path(tmp)/"index"),
                   "LLM_PROVIDER":"offline","OPENAI_API_KEY":""})
import logging; logging.disable(logging.WARNING)
from app.config import get_settings; get_settings.cache_clear()
from app.db import init_db; init_db()
from fastapi.testclient import TestClient
from app.main import app
P="/api/v1"

with TestClient(app) as c:
    tok = c.post(f"{P}/auth/register", json={"username":"kbadmin","email":"kb@example.com",
                 "password":"Sup3rSecret!"}).json()["access_token"]
    H={"Authorization":f"Bearer {tok}"}

    print("── before ──")
    print("  overview:", c.get(f"{P}/kb/overview").json())
    q = "Do you sell refurbished laptops?"
    pre = c.get(f"{P}/kb/search", params={"q":q,"top_k":1}).json()
    print(f"  search {q!r}: grounded={pre['grounded']} top={pre['results'][0]['chunk_id']}")

    print()
    print("── write requires a login ──")
    print("  anonymous POST ->", c.post(f"{P}/kb/faqs", json={
        "question":q,"answer":"x"*30,"category":"shipping"}).status_code, "(want 401)")

    print()
    print("── CREATE ──")
    r = c.post(f"{P}/kb/faqs", headers=H, json={
        "question": q,
        "answer": "Yes. Refurbished laptops are fully tested, carry a 6-month warranty "
                  "and have the standard 15-day return window for electronics.",
        "category": "returns_refunds", "tags": ["refurbished","laptop","warranty"]})
    print("  status:", r.status_code)
    d = r.json(); e = d["entry"]
    print(f"  chunk_id={e['chunk_id']} origin={e['origin']} status={e['status']}")
    print(f"  reindexed in {d['reindexed_ms']} ms -> {d['indexed_chunks']} chunks")
    print(f"  retrieval check: grounded={d['retrieval_check']['grounded']} "
          f"score={d['retrieval_check']['top_score']} top={d['retrieval_check']['top_chunks'][:2]}")
    entry_id = e["id"]

    print()
    print("── is it actually answerable in chat? ──")
    a = c.post(f"{P}/chat", json={"message":"do you sell refurbished laptops?"}).json()
    print(f"  {a['answer_type']} score={a['top_score']:.3f} sources={[s['chunk_id'] for s in a['sources']][:2]}")
    print(f"  {a['answer'][:130]}")

    print()
    print("── UPDATE (change the warranty length) ──")
    r = c.put(f"{P}/kb/faqs/{entry_id}", headers=H, json={
        "answer": "Yes. Refurbished laptops are fully tested, carry a 12-month warranty "
                  "and have the standard 15-day return window for electronics."}).json()
    print(f"  reindexed {r['reindexed_ms']} ms, grounded={r['retrieval_check']['grounded']}")
    a = c.post(f"{P}/chat", json={"message":"what warranty do refurbished laptops have?"}).json()
    print(f"  chat now says 12-month: {'12-month' in a['answer']} | 6-month gone: {'6-month' not in a['answer']}")

    print()
    print("── OVERRIDE an authored entry ──")
    r = c.post(f"{P}/kb/faqs", headers=H, json={
        "question":"What is your return policy?",
        "answer":"Our return window is now 45 days for every category, no exceptions.",
        "category":"returns_refunds","chunk_id":"FAQ-009"}).json()
    print(f"  origin={r['entry']['origin']} (want override)")
    a = c.post(f"{P}/chat", json={"message":"what is your return policy?"}).json()
    print(f"  chat reflects the override: {'45 days' in a['answer']}")
    override_id = r["entry"]["id"]

    print()
    print("── DISABLE an authored entry ──")
    r = c.post(f"{P}/kb/faqs/files/FAQ-033/disable", headers=H).json()
    print(f"  indexed now {r['indexed_chunks']} chunks")
    s2 = c.get(f"{P}/kb/search", params={"q":"how much does Plus cost","top_k":3}).json()
    print(f"  FAQ-033 still retrievable: {'FAQ-033' in [x['chunk_id'] for x in s2['results']]} (want False)")

    print()
    print("── DELETE the override (authored entry should come back) ──")
    r = c.delete(f"{P}/kb/faqs/{override_id}", headers=H).json()
    print(f"  deleted {r['deleted_chunk_id']}, indexed {r['indexed_chunks']}")
    a = c.post(f"{P}/chat", json={"message":"what is your return policy?"}).json()
    print(f"  back to the authored 30 days: {'30 days' in a['answer']} | override gone: {'45 days' not in a['answer']}")

    print()
    print("  final overview:", c.get(f"{P}/kb/overview").json())
