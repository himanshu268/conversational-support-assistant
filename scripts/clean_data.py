"""
Raw -> cleaned data pipeline.

Reads the messy artefacts in data/raw/ (helpdesk CSV export + HTML/MD/TXT policy
documents) and produces normalised, chunk-ready JSON in data/cleaned/:

    data/cleaned/faqs_cleaned.json      one record per FAQ
    data/cleaned/policies_cleaned.json  one record per policy document
    data/cleaned/knowledge_base.jsonl   flat chunk list consumed by the indexer
    data/cleaned/cleaning_report.json   what changed, for the write-up

Run:  python scripts/clean_data.py
"""
from __future__ import annotations

import csv
import html
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "cleaned"

# ---------------------------------------------------------------- text cleaning

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t ]+")
MULTINEWLINE_RE = re.compile(r"\n{3,}")

# Characters that break tokenizers / look ugly in a chat bubble.
UNICODE_FIXES = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": " - ", "‑": "-", "−": "-",
    "…": "...", " ": " ", "​": "", "﻿": "",
    "×": "x", "•": "-",
}

# Domain spelling normalisation: the raw export was typed by many agents.
SPELLING_FIXES = {
    r"\brecieve": "receive",
    r"\bthumbns\b": "thumbs",
    r"\bunauthorized\b": "unauthorised",
    r"\bhrs\b": "hours",
    r"\bcant\b": "can't",
    r"\bdont\b": "don't",
}

CURRENCY_FIXES = {
    "Rs.": "INR ",
    "₹": "INR ",
}


def strip_markup(text: str) -> str:
    """Remove HTML tags/entities and markdown decoration, keeping list structure."""
    text = html.unescape(html.unescape(text))          # &amp;#45; needs two passes
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</(p|li|h[1-6]|tr|ul|table)>", "\n", text, flags=re.I)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.I)
    text = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " -> ", text, flags=re.I)   # table row cells
    text = TAG_RE.sub("", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)   # md headings
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)                # md bold
    text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)         # md italics
    text = re.sub(r"`([^`]+)`", r"\1", text)                    # md code
    text = re.sub(r"^\s*[\*\+]\s+", "- ", text, flags=re.M)     # md bullets
    text = re.sub(r"^\s*[-=]{3,}\s*$", "", text, flags=re.M)    # rules
    text = _flatten_md_tables(text)
    return text


def normalise_text(text: str) -> str:
    """Unicode + whitespace + spelling + currency normalisation."""
    text = unicodedata.normalize("NFKC", text)
    for bad, good in UNICODE_FIXES.items():
        text = text.replace(bad, good)
    for bad, good in CURRENCY_FIXES.items():
        text = text.replace(bad, good)
    for pattern, good in SPELLING_FIXES.items():
        text = re.sub(pattern, good, text, flags=re.I)
    text = re.sub(r"INR\s+", "INR ", text)
    text = WS_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = MULTINEWLINE_RE.sub("\n\n", text)
    # " ?" / " !" / " ," left behind by sloppy typing
    text = re.sub(r"\s+([?!,.;:])", r"\1", text)
    # "?!!" / "!!" -> a single mark; a question mark wins over an exclamation.
    text = re.sub(r"[?!]{2,}", lambda m: "?" if "?" in m.group(0) else "!", text)
    return text.strip()


def clean(text: str) -> str:
    return normalise_text(strip_markup(text))


def titlecase_question(q: str) -> str:
    """'HOW LONG DOES A REFUND TAKE?!!' -> 'How long does a refund take?'"""
    q = clean(q)
    if q.isupper() or sum(c.isupper() for c in q) > len(q) * 0.6:
        q = q.capitalize()
    q = q[:1].upper() + q[1:] if q else q
    if q and q[-1] not in ".?!":
        q += "?" if re.match(r"^(how|what|why|when|where|who|can|do|does|is|are|will|should|i)\b", q, re.I) else ""
    return q


MD_TABLE_ROW_RE = re.compile(r"^\s*\|(.+)\|\s*$", re.M)


def _flatten_md_tables(text: str) -> str:
    """Turn a markdown pipe table into 'Header: value | Header: value' lines.

    Vector search over a raw '|---|---|' separator row is pure noise, and an LLM
    reads flattened rows just as well as a rendered table.
    """
    out, header = [], None
    for line in text.splitlines():
        m = MD_TABLE_ROW_RE.match(line)
        if not m:
            header = None
            out.append(line)
            continue
        cells = [c.strip() for c in m.group(1).split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
            continue                                  # separator row
        if header is None:
            header = cells
            continue                                  # header row folds into the data rows
        pairs = [f"{h}: {c}" for h, c in zip(header, cells) if c]
        out.append("- " + " | ".join(pairs) if pairs else line)
    return "\n".join(out)


MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}


def _iso_date(text: str) -> str:
    """'20 June 2026' -> '2026-06-20'.

    The FAQ export already carries ISO dates while the policy documents write theirs in
    prose. Retrieval puts both in front of the model so it can prefer the more recent
    source when two chunks disagree, and asking it to compare two date formats to do that
    is a needless way to get it wrong.
    """
    m = re.match(r"\s*(\d{1,2})\s+([A-Za-z]+)\s+(20\d\d)\s*$", text or "")
    if not m:
        return (text or "").strip()
    day, month, year = m.group(1), MONTHS.get(m.group(2).lower()), m.group(3)
    return f"{year}-{month:02d}-{int(day):02d}" if month else text.strip()


def _readable_heading(heading: str) -> str:
    """'RESPONSE AND RESOLUTION TARGETS' -> 'Response and Resolution Targets'."""
    if not heading:
        return heading
    letters = [c for c in heading if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.8:
        small = {"and", "or", "the", "a", "an", "to", "of", "for", "on", "in", "with"}
        words = [w if w.lower() in {"ai", "cod", "gst", "otp", "upi", "emi", "sla"} else
                 (w.lower() if w.lower() in small else w.capitalize())
                 for w in heading.split()]
        heading = " ".join(words)
        heading = heading[:1].upper() + heading[1:]
    return heading

# ---------------------------------------------------------------- FAQ pipeline

CATEGORY_LABELS = {
    "order_tracking": "Order Tracking & Delivery Status",
    "returns_refunds": "Returns, Refunds & Cancellation",
    "shipping": "Shipping & Delivery",
    "technical_support": "Technical Support",
    "subscription_pricing": "Subscription & Pricing",
    "payments_billing": "Payments & Billing",
    "account_security": "Account & Security",
}


def clean_faqs(report: dict) -> list[dict]:
    src = RAW / "faqs_raw.csv"
    rows: list[dict] = []
    seen_questions: dict[str, str] = {}
    with src.open(newline="", encoding="utf-8") as fh:
        for raw_row in csv.DictReader(fh):
            raw_q = raw_row["question"]
            raw_a = raw_row["answer"]
            question = titlecase_question(raw_q)
            answer = clean(raw_a)
            key = re.sub(r"[^a-z0-9]+", "", question.lower())
            if key in seen_questions:                      # dedupe
                report["faq_duplicates_dropped"].append(raw_row["id"])
                continue
            seen_questions[key] = raw_row["id"]
            if not question or not answer:
                report["faq_empty_dropped"].append(raw_row["id"])
                continue
            if raw_q != question or raw_a != answer:
                report["faq_rows_modified"] += 1
            tags = sorted({clean(t).lower() for t in raw_row["tags"].split(",") if clean(t)})
            category = raw_row["category"].strip().lower()
            rows.append({
                "id": raw_row["id"].strip(),
                "category": category,
                "category_label": CATEGORY_LABELS.get(category, category.replace("_", " ").title()),
                "question": question,
                "answer": answer,
                "tags": tags,
                "last_updated": raw_row["last_updated"].strip(),
                "source": "faqs_raw.csv",
                "char_len": len(answer),
            })
    report["faq_count"] = len(rows)
    return rows


# ------------------------------------------------------------- policy pipeline

POLICY_META = {
    "return_refund_policy.raw.html": ("POL-RETURNS", "Return & Refund Policy", "returns_refunds"),
    "shipping_delivery_policy.raw.html": ("POL-SHIPPING", "Shipping & Delivery Policy", "shipping"),
    "membership_pricing_policy.raw.md": ("POL-MEMBERSHIP", "ShopSphere Plus Membership & Pricing Terms", "subscription_pricing"),
    "support_escalation_policy.raw.txt": ("POL-SUPPORT", "Customer Support & Escalation Policy", "technical_support"),
}

SECTION_RE = re.compile(r"^\s*(\d{1,2})[\.\)]\s+(.{3,90})$", re.M)


def split_sections(text: str, doc_title: str) -> list[dict]:
    """Split a cleaned policy doc into numbered sections; keep the preamble."""
    matches = list(SECTION_RE.finditer(text))
    if not matches:
        return [{"section_no": None, "heading": doc_title, "body": text}]
    sections = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append({"section_no": None, "heading": f"{doc_title} - Overview", "body": preamble})
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        heading = _readable_heading(normalise_text(m.group(2)).rstrip(":").strip())
        body = text[m.end(): end].strip()
        if not body:
            continue
        sections.append({"section_no": int(m.group(1)), "heading": heading, "body": body})
    return sections


def clean_policies(report: dict) -> list[dict]:
    docs = []
    for path in sorted((RAW / "policies").glob("*")):
        if path.name not in POLICY_META:
            continue
        doc_id, title, category = POLICY_META[path.name]
        raw = path.read_text(encoding="utf-8")
        body = clean(raw)
        body = re.sub(r"^ShopSphere\s*-\s*.*Policy\s*$", "", body, flags=re.M | re.I)
        version = (re.search(r"Version\s*([\d.]+)", body) or [None, "1.0"])[1]
        effective = _iso_date(
            (re.search(r"Effective\s+([0-9]{1,2}\s+\w+\s+20\d\d)", body) or [None, ""])[1]
        )
        sections = split_sections(body, title)
        docs.append({
            "id": doc_id,
            "title": title,
            "category": category,
            "category_label": CATEGORY_LABELS.get(category, category),
            "version": version,
            "effective_date": effective,
            "source": path.name,
            "raw_chars": len(raw),
            "clean_chars": len(body),
            "sections": sections,
            "body": body,
        })
        report["policy_chars_removed"] += len(raw) - len(body)
    report["policy_count"] = len(docs)
    report["policy_sections"] = sum(len(d["sections"]) for d in docs)
    return docs


# ------------------------------------------------------- unified knowledge base

def build_knowledge_base(faqs: list[dict], policies: list[dict]) -> list[dict]:
    """One flat, retrieval-ready chunk list. `text` is what gets embedded."""
    chunks: list[dict] = []
    for f in faqs:
        chunks.append({
            "chunk_id": f"{f['id']}",
            "doc_id": f["id"],
            "doc_type": "faq",
            "title": f["question"],
            "category": f["category"],
            "category_label": f["category_label"],
            "tags": f["tags"],
            "citation": f"FAQ {f['id']} - {f['question']}",
            "last_updated": f["last_updated"],
            # Question + tags + answer: retrieval matches user phrasing, the LLM reads the answer.
            "text": f"Q: {f['question']}\nCategory: {f['category_label']}\nA: {f['answer']}",
        })
    for p in policies:
        for i, s in enumerate(p["sections"], start=1):
            heading = s["heading"]
            chunks.append({
                "chunk_id": f"{p['id']}-S{i:02d}",
                "doc_id": p["id"],
                "doc_type": "policy",
                "title": f"{p['title']} - {heading}",
                "category": p["category"],
                "category_label": p["category_label"],
                "tags": [],
                "citation": f"{p['title']} v{p['version']}, section {s['section_no'] or '-'}: {heading}",
                "last_updated": p["effective_date"],
                "text": f"{p['title']} (v{p['version']}) - {heading}\n{s['body']}",
            })
    return chunks


def main() -> int:
    CLEAN.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "faq_count": 0, "faq_rows_modified": 0,
        "faq_duplicates_dropped": [], "faq_empty_dropped": [],
        "policy_count": 0, "policy_sections": 0, "policy_chars_removed": 0,
    }
    faqs = clean_faqs(report)
    policies = clean_policies(report)
    kb = build_knowledge_base(faqs, policies)

    (CLEAN / "faqs_cleaned.json").write_text(json.dumps(faqs, indent=2, ensure_ascii=False), encoding="utf-8")
    (CLEAN / "policies_cleaned.json").write_text(json.dumps(policies, indent=2, ensure_ascii=False), encoding="utf-8")
    with (CLEAN / "knowledge_base.jsonl").open("w", encoding="utf-8") as fh:
        for c in kb:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    report["knowledge_base_chunks"] = len(kb)
    report["chunks_by_type"] = {
        "faq": sum(1 for c in kb if c["doc_type"] == "faq"),
        "policy": sum(1 for c in kb if c["doc_type"] == "policy"),
    }
    report["chunks_by_category"] = {
        cat: sum(1 for c in kb if c["category"] == cat)
        for cat in sorted({c["category"] for c in kb})
    }
    report["avg_chunk_chars"] = round(sum(len(c["text"]) for c in kb) / max(len(kb), 1), 1)
    (CLEAN / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"FAQs cleaned      : {report['faq_count']} ({report['faq_rows_modified']} normalised)")
    print(f"Policies cleaned  : {report['policy_count']} -> {report['policy_sections']} sections")
    print(f"KB chunks written  : {len(kb)} (avg {report['avg_chunk_chars']} chars)")
    print(f"Markup chars removed from policies: {report['policy_chars_removed']}")
    print(f"Output -> {CLEAN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
