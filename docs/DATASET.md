# Dataset

Domain: **e-commerce customer support** for a fictional retailer, ShopSphere.

Both raw and cleaned versions ship, as the assignment requires. The raw files are
written the way real support content actually arrives — a helpdesk CSV export with
HTML in the answer fields, and policy documents in three different formats.

## Files

```
data/
├── raw/
│   ├── faqs_raw.csv                              50 FAQs, HTML + entities + typos
│   └── policies/
│       ├── return_refund_policy.raw.html         v4.2  (HTML, incl. a <table>)
│       ├── shipping_delivery_policy.raw.html     v3.8  (HTML)
│       ├── membership_pricing_policy.raw.md      v2.5  (Markdown, pipe table)
│       └── support_escalation_policy.raw.txt     v5.1  (plain text)
├── cleaned/
│   ├── faqs_cleaned.json                         normalised, deduped, typed
│   ├── policies_cleaned.json                     split into 36 numbered sections
│   ├── knowledge_base.jsonl                      86 retrieval-ready chunks
│   └── cleaning_report.json                      what changed, and how much
├── mock/customers.json                           4 customers, 7 orders, 2 returns
└── eval/eval_set.json                            45 labelled behavioural cases
```

Rebuild with `python scripts/clean_data.py`.

## Contents

| Category | FAQs | Policy sections |
|---|---:|---:|
| Order tracking & delivery status | 9 | — |
| Returns, refunds & cancellation | 9 | 9 |
| Shipping & delivery | 6 | 9 |
| Technical support | 8 | 9 |
| Subscription & pricing | 9 | 9 |
| Payments & billing | 5 | — |
| Account & security | 4 | — |
| **Total** | **50** | **36** |

The four topics the assignment names explicitly — order tracking, refund and
cancellation policy, technical support, subscription and pricing — are each
covered by both an FAQ set and a policy document, so answers can cite either the
short answer or the authoritative clause.

## What the cleaner does

`scripts/clean_data.py`, raw → cleaned:

1. **Markup** — HTML tags and double-encoded entities (`&amp;#45;` needs two
   passes), Markdown headings, bold, italics, code and bullets.
2. **Unicode** — NFKC, then curly quotes, en/em/non-breaking dashes, ellipses,
   zero-width and non-breaking spaces mapped to ASCII. `₹`/`Rs.` → `INR`.
3. **Whitespace** — collapse runs, strip per line, cap blank lines at one, fix
   space-before-punctuation from sloppy typing.
4. **Punctuation** — `?!!` collapses to `?`, not `!`: a question mark outranks an
   exclamation mark, which the first version got backwards.
5. **Tables → prose.** A `|---|---|` separator row is pure noise to a vector
   index. Markdown tables become `- Plan: Annual | Price: INR 1,499 / year`, and
   HTML table rows become `UPI / Wallet -> 1-2 business days`.
6. **Headings** — `RESPONSE AND RESOLUTION TARGETS` →
   `Response and Resolution Targets`, preserving known acronyms (COD, GST, OTP,
   UPI, EMI, AI).
7. **Questions** — de-shout `HOW LONG DOES A REFUND TAKE?!!` →
   `How long does a refund take?`
8. **Spelling** — a domain map (`recieve`→`receive`, `hrs`→`hours`, `cant`→
   `can't`).
9. **Structure** — policies split on numbered headings into `{section_no,
   heading, body}`, with version and effective date extracted.
10. **Dedupe** — questions normalised to a letters-only key; collisions dropped
    and reported.

Verified by `tests/test_data_and_retrieval.py`: no surviving HTML tag, entity,
double space or Markdown artefact anywhere in the cleaned corpus; 30–50 FAQs;
unique ids and questions; all four required domains present.

`->` in cleaned text is intentional — it is the flattened table cell separator and
the UI-path notation (`Account -> Membership -> Cancel`). The first version of
that test asserted no `>` at all and failed on the cleaner's own correct output.

## Chunking

One chunk per FAQ, one per policy section. Average 309 characters, so no chunk is
truncated in a prompt and none dilutes its own embedding.

FAQ chunks embed question + category + answer together:

```
Q: How long does a refund take?
Category: Returns, Refunds & Cancellation
A: Refund is initiated after quality check at our warehouse (1-2 business days...)
```

The question text is what makes paraphrase retrieval work — a customer asking
"when do I get my money back" matches the question line long before it matches the
answer body.

Each chunk also carries a `citation` string (`FAQ FAQ-011 - How long does a refund
take?`, `Return & Refund Policy v4.2, section 5: Refund timelines`) that is what
the API returns and the UI displays. Answers are traceable to a document and a
clause, not just to a chunk id.

## One deliberate imperfection

`FAQ-026` ("payment failed but money was deducted") is categorised
`technical_support`, even though customers ask it as a billing question. It is left
that way because it is realistic — support taxonomies are always a bit wrong — and
because it is the case that proved hard category filtering was the wrong design.
With a filter, a `PAYMENT_BILLING` intent could not see it at all. With a ×1.12
category boost the chunk still wins on its own merits. See
[ARCHITECTURE.md](ARCHITECTURE.md#retrieval).

## Mock CRM

`data/mock/customers.json` — 4 customers across membership tiers and cities, 7
orders spanning `in_transit`, `delayed`, `packed`, `delivered`,
`customs_clearance` and `delivered_disputed`, plus 2 open returns.

Dates are stored as **offsets** (`placed_days_ago`, `eta_in_days`,
`last_scan_hours_ago`) and resolved to real timestamps at load time, so a demo
run six months from now still shows a parcel arriving tomorrow rather than an ETA
in the past.

Each order also carries `allowed_actions` derived from its status
(`processing` → cancel/edit address; `packed` → cancel blocked, self-pickup;
`delivered` → return/replace). That keeps "can I still cancel this?" a data
lookup rather than something the model has to infer from policy prose.

## Evaluation set

`data/eval/eval_set.json` — 45 labelled cases: 33 that must be answered from the
KB, 6 out-of-scope that must be refused, 3 that must reach a human, 2 small talk,
and 1 security incident that must escalate *even though* the KB can answer it.

Each case declares the expected route, the chunk ids a correct retrieval must
surface (recall@k), and literal strings a correct answer must contain — so
"the right policy, with the right number in it" is checked, not just topical
relevance.
