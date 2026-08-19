import os, tempfile, io, json
from pathlib import Path
tmp = tempfile.mkdtemp()
os.environ.update({"DB_PATH": str(Path(tmp)/"a.db"), "CHECKPOINT_DB_PATH": str(Path(tmp)/"b.db"),
                   "INDEX_DIR": str(Path(tmp)/"index"), "LLM_PROVIDER":"offline","OPENAI_API_KEY":""})
import logging; logging.disable(logging.WARNING)
from app.config import get_settings; get_settings.cache_clear()
from app.db import init_db; init_db()
from fastapi.testclient import TestClient
from app.main import app
P="/api/v1"

DOC = b"""# Refurbished Device Warranty

All refurbished devices are covered for 12 months from the delivery date. Coverage
begins when the courier marks the parcel delivered, not when the order was placed.

## What is excluded

Physical damage, liquid damage and unauthorised repairs are not covered. Battery wear
below 80 percent of original capacity is treated as normal use, not a fault. Cosmetic
marks disclosed on the product page at the time of purchase are also excluded.

## Making a claim

Open Account then Warranty Claims, upload a photo of the fault, and we respond within
2 business days. Approved claims are collected by our courier at no charge, and
replacement units ship within 5 business days of approval.

## Out of warranty repairs

Paid repairs are always quoted before any work begins, and a quote stays valid for
14 days. Devices declined for repair are returned free of charge within 7 business days.
"""

with TestClient(app) as c:
    tok = c.post(f"{P}/auth/register", json={"username":"docadmin","email":"d@example.com",
                 "password":"Sup3rSecret!"}).json()["access_token"]
    H={"Authorization":f"Bearer {tok}"}

    print("── answers are now visible on file entries ──")
    files = c.get(f"{P}/kb/faqs/files").json()
    f0 = next(f for f in files if f["chunk_id"]=="FAQ-009")
    print(f"  {f0['chunk_id']}: {f0['question']}")
    print(f"  answer: {f0['answer'][:110]}…")

    print()
    print("── upload requires auth ──")
    r = c.post(f"{P}/kb/documents", params={"category":"returns_refunds"},
               files={"file": ("w.md", DOC, "text/markdown")})
    print("  anonymous ->", r.status_code, "(want 401)")

    print()
    print("── UPLOAD a document ──")
    r = c.post(f"{P}/kb/documents", headers=H, params={"category":"returns_refunds"},
               files={"file": ("refurbished_warranty.md", DOC, "text/markdown")})
    print("  status:", r.status_code)
    d = r.json()
    doc = d["document"]
    print(f"  {doc['title']!r} · {doc['chunk_count']} chunks · {doc['char_count']} chars · {doc['size_bytes']}B")
    print(f"  re-embedded in {d['reindexed_ms']} ms -> {d['indexed_chunks']} chunks indexed")
    for ch in d["chunks"]:
        print(f"    {ch['chunk_id']:34} {ch['chars']:4}c  {ch['heading'][:46]}")

    print()
    print("── is the document content retrievable? ──")
    for q in ["how long is the warranty on a refurbished device",
              "is liquid damage covered",
              "how do I claim a warranty repair",
              "how long is a repair quote valid"]:
        s = c.get(f"{P}/kb/search", params={"q":q,"top_k":1}).json()
        top = s["results"][0]
        print(f"  {s['top_score']:.3f} {'OK ' if s['grounded'] else 'no '} {top['chunk_id'][:32]:32} | {q}")

    print()
    print("── answerable in chat? ──")
    a = c.post(f"{P}/chat", json={"message":"is liquid damage covered on refurbished devices?"}).json()
    print(f"  {a['answer_type']} score={a['top_score']:.3f} verified={a['verification']['ok']}")
    print(f"  {a['answer'][:150]}")

    print()
    print("── overview ──")
    print(" ", {k:v for k,v in c.get(f"{P}/kb/overview").json().items() if k!='categories'})

    print()
    print("── DELETE the document removes all its chunks ──")
    r = c.delete(f"{P}/kb/documents/{doc['id']}", headers=H).json()
    print(f"  indexed now {r['indexed_chunks']}")
    s = c.get(f"{P}/kb/search", params={"q":"is liquid damage covered","top_k":1}).json()
    print(f"  still retrievable: {s['grounded']} (want False)")
    print(" ", {k:v for k,v in c.get(f"{P}/kb/overview").json().items() if k!='categories'})

    print()
    print("── rejections ──")
    for name, blob, ct in [("bad.exe", b"MZ", "application/octet-stream"),
                           ("empty.txt", b"   ", "text/plain")]:
        r = c.post(f"{P}/kb/documents", headers=H, params={"category":"shipping"},
                   files={"file": (name, blob, ct)})
        print(f"  {name}: {r.status_code} {str(r.json().get('detail'))[:70]}")
