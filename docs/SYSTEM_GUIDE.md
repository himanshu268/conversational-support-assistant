# System guide

The complete reference: architecture, every API surface and why it exists, exactly
where each kind of data is stored, what is real versus mock, what is committed versus
generated, how to run it in Docker, and what I would do next.

Every number here was read off the running system, not written from memory.

**Contents**

1. [The stack, and why](#1-the-stack-and-why)
2. [Architecture](#2-architecture)
3. [Where every piece of data lives](#3-where-every-piece-of-data-lives)
4. [Real vs mock data](#4-real-vs-mock-data)
5. [How the FAQs are stored](#5-how-the-faqs-are-stored)
6. [The vector store — is it connected?](#6-the-vector-store--is-it-connected)
7. [Tracked vs generated](#7-tracked-vs-generated)
8. [The agent graph](#8-the-agent-graph)
9. [The API: 28 endpoints](#9-the-api-28-endpoints)
10. [How the frontends use it](#10-how-the-frontends-use-it)
11. [One request, end to end](#11-one-request-end-to-end)
12. [Running it in Docker](#12-running-it-in-docker)
13. [How the code is organised](#13-how-the-code-is-organised)
14. [Measured behaviour](#14-measured-behaviour)
15. [Recommendations](#15-recommendations)

---

## 1. The stack, and why

A multi-turn support assistant for a fictional retailer, ShopSphere. It answers only
from a curated knowledge base, verifies each answer against its own sources before
returning it, and hands the conversation to a human when it should not be answering.

| Layer | Choice | Why this one |
|---|---|---|
| API | `FastAPI 0.141` | OpenAPI docs generated from the Pydantic models, so `/docs` is always accurate rather than hand-maintained. Sync endpoints run in a threadpool, which suits blocking LLM calls. |
| Orchestration | `LangGraph 1.2` | The conversation is a state machine with real branches (answer / clarify / refuse / escalate). A graph makes routing inspectable and gives suspend-resume for the human handoff via `interrupt()`. |
| Model | `gpt-5-mini`, reasoning `low` | Reasoning on. Note that gpt-5 honours `temperature` only when reasoning is off, so repeatability comes from the answer contract and the verification pass rather than the sampler — see [ARCHITECTURE.md](ARCHITECTURE.md#reasoning-models-change-what-determinism-means). |
| LLM plumbing | `LangChain 1.3` | `init_chat_model` talks to any OpenAI-compatible endpoint, so a self-hosted or gateway model is one env var away. Structured output gives typed intent classification. |
| Embeddings | `all-MiniLM-L6-v2`, local | Free, deterministic, offline, and independent of the chat provider — the retrieval layer keeps working even against an endpoint with no embeddings route. |
| Vector store | `FAISS` (default) or `Chroma` | See [§6](#6-the-vector-store--is-it-connected). Both behind one adapter; identical results. |
| Keyword search | `rank-bm25` | Dense search misses exact tokens customers type: order IDs, `COD`, `AWB`, `Plus`. Hybrid catches both. |
| Sentiment | `NLTK VADER` + domain layer | Deterministic and per-turn. VADER alone misreads support text, so a frustration layer sits on top. |
| Persistence | `SQLite` ×2 + `SQLAlchemy 2.0` | Zero-setup for a reviewer. Two separate files because agent memory and the audit log have different lifecycles — see [§3](#3-where-every-piece-of-data-lives). |

**The decision to lead with:** grounding is enforced by **control flow and
post-generation verification**, not by prompt wording. The router refuses to call the
model when retrieval confidence is below threshold, and every generated answer is then
checked against its own sources before it is returned. A prompt is a request a model
can decline; a code path it never takes is a guarantee. See [SAFETY.md](SAFETY.md).

---

## 2. Architecture

```
 Web chat UI          Streamlit            Terminal CLI
 (served at /)        (:8501)              (in-process or HTTP)
      │                   │                      │
      └───────────────────┴──────────────────────┘
                          │  HTTP / JSON
              ┌───────────▼────────────┐
              │  FastAPI routers       │  app/api/  · 28 endpoints
              │  auth chat stream      │
              │  feedback crm admin    │
              └───────────┬────────────┘
                          │
              ┌───────────▼────────────┐
              │  Service layer         │  app/services/
              │  sessions, logging,    │───── writes ──▶ shopsphere.db
              │  escalation, feedback  │                 (audit + accounts)
              └───────────┬────────────┘
                          │  graph.invoke(thread_id = session_id)
              ┌───────────▼────────────┐
              │  LangGraph agent       │  app/agent/  · 11 nodes
              │                        │───── tool ───▶ mock CRM fixture
              └──────┬──────────┬──────┘
                     │          │
              vector store   checkpoints.db
              (read only)    (conversation memory)
```

Five layers, each with one job. **Only the service layer writes the audit database;
only the graph writes checkpoints.** A graph node never opens a database session,
which is what keeps the agent testable without the API.

---

## 3. Where every piece of data lives

Four distinct stores, deliberately not one. Content, vectors, agent memory and audit
records have completely different lifecycles; mixing them is the usual way a RAG
project becomes unmaintainable.

| Store | Path | In git | Owns |
|---|---|:--:|---|
| Authored content | `data/raw/`, `data/cleaned/` | yes | 50 FAQs, 4 policy documents, the 86-chunk knowledge base |
| Fixtures | `data/mock/`, `data/eval/` | yes | 4 customers / 7 orders / 2 returns; 45 + 32 labelled eval cases |
| Vector index | `storage/index/` (`/app/index` in Docker) | **no** | 86 × 384 vectors, 181 KB on FAISS |
| Conversation memory | `storage/checkpoints.db` | **no** | LangGraph `SqliteSaver`, keyed on `thread_id` = session id |
| Audit + accounts | `storage/shopsphere.db` | **no** | 5 SQLAlchemy tables |

### Is there a database? Yes — for two things

**Conversation memory** (`checkpoints.db`) is what makes turn 3 understand "it".
Written by LangGraph's `SqliteSaver`, keyed on `thread_id` (the session id). It holds
the message list, the running summary and the per-session counters. It survives a
process restart — which is what makes the suspend/resume human handoff work across
requests — and it is safe to delete.

**The audit record** (`shopsphere.db`), 5 tables:

| Table | Cols | Holds | Why it exists |
|---|--:|---|---|
| `users` | 8 | username, email, bcrypt hash, `customer_id` | JWT auth and multi-user session ownership. `customer_id` is a pointer into the CRM fixture, not a foreign key. |
| `chat_sessions` | 12 | owner, channel, status, turn count, escalated flag, frustration counter | One row per conversation. Ownership is enforced here — a logged-in user's session returns 403 to anyone else. |
| `message_logs` | 21 | role, content, intent, sentiment, score, `sources`, `verification`, `verified`, latency, tokens, provider | The brief's "store queries and responses with timestamps", plus everything needed to explain *why* an answer came out that way. |
| `feedback` | 9 | rating, comment, reason, review status, reviewer note | Thumbs up/down and the review queue that drives prompt and KB refinement. |
| `kb_documents` | 10 | filename, title, category, chunk and char counts, author | Uploaded documents; the chunks are `kb_entries` rows referencing this |
| `kb_entries` | 13 | question, answer, category, tags, status, origin, author | Runtime knowledge-base edits — see [§5b](#5b-editing-the-knowledge-base-at-runtime) |
| `escalations` | 14 | ticket id, reason, priority, queue position, transcript JSON | The human handoff. The transcript is snapshotted onto the ticket so the agent never asks the customer to repeat themselves. |

### Is there a database for content or orders? No

- **The authored knowledge base is files, not rows.** `data/cleaned/knowledge_base.jsonl`
  is the baseline for retrieval, and the vector store holds a *derived copy* — vectors
  plus chunk text. Edit the raw files → `make data index` → the store follows.
- **Runtime edits are rows.** The `kb_entries` table holds what an operator changes
  through `/admin`: new entries, overrides of authored ones by `chunk_id`, and retired
  chunks. `load_chunks()` merges the two, so the embedded corpus is
  files + additions + overrides − retired. See [§5b](#5b-editing-the-knowledge-base-at-runtime).
- **Order and customer data is not in the database at all.** There is no `orders` or
  `customers` table. It is served by the mock CRM from `data/mock/customers.json`,
  exactly as a real deployment would call an external OMS over HTTP.

### Why two SQLite files rather than one

Different lifecycles. Checkpoints are the agent's working memory: high-churn, safe to
delete, and owned entirely by LangGraph's own schema. The audit log is the durable
record that feedback, analytics and escalation transcripts read from. Sharing one file
would couple a library's migrations to our reporting data, and clearing stuck agent
state would mean deleting the audit trail with it.

---

## 4. Real vs mock data

Worth being precise about, because "it's all dummy data" is both inaccurate and a weak
answer. Three different categories:

| Data | Status | Detail |
|---|---|---|
| 50 FAQs + 4 policy documents | **Authored, not generated** | Hand-written for a fictional retailer, in deliberately messy raw form (HTML, entities, shouting, typos, tables) so the cleaning pipeline has real work to do. This is the assignment's required custom dataset. |
| Customers, orders, returns | **Mock fixture — by design** | 4 customers, 7 orders, 2 returns in `data/mock/customers.json`, exposed over HTTP as a stand-in OMS. The brief asks for a "customer profile API (mock or real)". |
| Users, sessions, messages, feedback, tickets | **Real rows, created at runtime** | Nothing is faked. Registering writes a real bcrypt-hashed user; every turn writes real log rows; a handoff writes a real ticket with a real transcript. |
| Demo conversations | **Genuinely executed, then stored** | `scripts/seed_demo.py` does not insert fabricated rows. It runs 6 real conversations plus 3 escalations through the actual graph, so the seeded state is indistinguishable from use. |

One detail worth mentioning unprompted: order dates in the fixture are stored as
*offsets* — `placed_days_ago`, `eta_in_days`, `last_scan_hours_ago` — and resolved to
real timestamps when loaded. A demo six months from now still shows a parcel arriving
tomorrow rather than an ETA in the past. Each order also carries `allowed_actions`
derived from its status, so "can I still cancel this?" is a data lookup rather than
something the model has to infer from policy prose.

---

## 5. How the FAQs are stored

The brief asks for 30–50 FAQs in **both raw and cleaned form**. There are 50, plus 4
policy documents, and the path from one to the other is a script rather than manual
editing — so the cleaning is reproducible and testable.

```
data/raw/faqs_raw.csv      ─┐
data/raw/policies/ ×4      ─┘─▶ clean_data.py ─▶ data/cleaned/faqs_cleaned.json
   (in git)                                      data/cleaned/policies_cleaned.json
                                                 data/cleaned/knowledge_base.jsonl
                                                        (86 chunks, in git)
                                                              │
                                    build_index.py ──────────┬┴──────────┐
                                                             ▼           ▼
                                              storage/index/  (vectors)  BM25 corpus
                                              (rebuilt, not in git)      (in memory)
```

Both retrieval channels read the same JSONL, so there is no way for them to describe
different corpora.

### What the cleaner does

`scripts/clean_data.py` handles double-encoded HTML entities (`&amp;#45;` needs two
passes), Unicode normalisation, whitespace collapse, de-shouting questions, a domain
spelling map, and structural work: policy documents are split on numbered headings into
`{section_no, heading, body}`, and tables are flattened into prose because a
`|---|---|` separator row is pure noise to a vector index.

Verified by 26 tests — no surviving HTML tag, entity, double space or Markdown artefact
anywhere in the cleaned corpus, FAQ count inside the brief's 30–50 range, unique ids and
questions, and all four required domains present.

### What actually gets embedded

```
Q: How do i track my order?
Category: Order Tracking & Delivery Status
A: You can track your order from My Orders → select the order → Track Shipment...
```

Question, category and answer are embedded **together**. The question line is what makes
paraphrase retrieval work: someone asking "when do I get my money back" matches it long
before it matches the answer body.

---

## 5b. Editing the knowledge base at runtime

FAQs can be added, edited, overridden, retired and deleted from **`/admin`** — no file
editing and no redeploy.

### Why a table rather than writing back to the CSV

| | Reason |
|---|---|
| **Persistence** | The container's `data/` is baked into the image, so a file write is lost on restart. The table lives in the mounted volume. |
| **Auditability** | Rows carry author, timestamps and a note. A web request rewriting a CSV has no history and no concurrency story. |
| **Reviewability** | The authored corpus stays a clean git diff. A `disabled` row can retire an authored FAQ *without* editing the file it came from. |

### The merge

`load_chunks()` combines both layers, and it is the only place the rules live, so
retrieval and the admin screen cannot disagree:

```
authored files (86)
  − rows marked disabled
  + rows whose chunk_id matches a file chunk   → replace it
  + rows with a new chunk_id                   → added
  = the corpus that gets embedded
```

### Uploading documents

`POST /api/v1/kb/documents` accepts `.txt`, `.md`, `.html`, `.csv`, `.json` and
text-based `.pdf` (up to 2 MB). Each upload is parsed, chunked, and stored as ordinary
knowledge-base entries pointing back at a `kb_documents` row — so **uploaded content
rides the same merge, embedding, retrieval and citation path as a hand-written FAQ.**
There is no second retrieval path to keep in sync.

Chunking is by structure first, size second: split on the document's own headings and
blank lines, then pack pieces into ~700-character windows with a small overlap.
Fixed-width splitting is what produces chunks that begin mid-sentence and retrieve
badly; respecting paragraph boundaries costs nothing and keeps each chunk readable on
its own, which matters because the model may only be shown one of them. Undersized
pieces are merged rather than emitted — a 200-character fragment retrieves worse than a
coherent 600-character chunk.

Each chunk gets a synthetic question line from its heading (`"<title> - <heading>"`),
for the same reason FAQ chunks embed their question: paraphrase matching works against
the question far more than the body.

Deleting a document cascades to every chunk it contributed.

### Where an uploaded document actually lives

Worth being exact about, because "we store it in the vector database" is only a third of
the answer:

| Piece | Where | Rebuildable? |
|---|---|---|
| **The original file bytes** | **nowhere — discarded after parsing** | no |
| Extracted chunk text | SQLite `kb_entries.answer` | source of truth |
| Upload metadata (filename, size, chunk count) | SQLite `kb_documents` | source of truth |
| Embeddings | the vector store — `index.faiss`, or Chroma | yes, from SQLite |
| A second copy of the chunk text | the vector store's docstore (`index.pkl`) | yes, from SQLite |

So the direction of dependency is one-way: **the vector store can always be rebuilt from
SQLite, and SQLite cannot be rebuilt from the vector store or from the file** — because
the file no longer exists. The text in `kb_entries` is the thing to back up.

Keeping only the extracted text is deliberate: it is what retrieval needs, it keeps the
database small, and it avoids holding customer-uploaded binaries. It has one real cost,
stated here rather than discovered later:

> **You cannot re-chunk an existing document.** If the chunking strategy changes — a
> different window size, better PDF extraction — existing documents keep their old
> chunks and have to be re-uploaded to benefit. Retaining the original as a blob on
> `kb_documents` (the 2 MB upload cap already bounds it) would fix that and enable a
> "download original" and "re-chunk" action. It is a deliberate omission, not an
> oversight — see [Recommendations](#15-recommendations).

### Why retiring an authored FAQ leaves a row behind

The natural question when you retire something and a row appears: why was it not just
deleted? Because there is nothing to delete.

An authored FAQ lives in `data/cleaned/knowledge_base.jsonl`, which is version-controlled
and baked into the container image. Deleting from it at runtime would mean a web request
rewriting a git-tracked file — losing the reviewable diff, and being reverted on the next
container restart anyway. So retiring writes a **marker row** that removes the entry
during the merge:

| Action | What happens to the row | Effect on the index |
|---|---|---|
| Retire an authored FAQ | a `disabled` marker row is **created** | that chunk is excluded |
| Un-retire it | the marker row is **deleted** | the authored chunk returns |
| Delete a runtime FAQ (added here) | the row is **deleted** | the chunk is gone for good |
| Revert an override | the override row is **deleted** | the authored version returns |

So for an authored entry the row *is* the retirement, and deleting it is what brings the
FAQ back. That made the UI actively misleading at first — the button said **Delete** while
doing the opposite. It now reads **Un-retire** or **Revert to authored**, the state column
says *not indexed* rather than *disabled*, and the row explains that the text still exists
in `data/`. Pinned by `test_the_ui_labels_the_action_by_what_it_does_not_by_the_verb`.

The trade-off is deliberate: a retirement is reversible and leaves an audit trail, and the
authored corpus stays a clean diff. The cost is that `kb_entries` accumulates one row per
retired entry — which is the point, not a leak.

**A retired chunk is never used to generate an answer**, and that holds three ways over:
it is excluded from the merged corpus, so the retriever cannot resolve it; its vector is
removed from the store on reindex; and even against a *stale* index the retriever drops
any id the merged list no longer knows, before scoring it.

That guarantee was broken until it was tested for. The `retrieve` node carries
`CachePolicy(ttl=300)`, and `reindex()` was not invalidating it — so the index and the
retriever were both correct while the node never ran to consult them, and a retired FAQ
kept reaching the model for up to five minutes. Reproduced, fixed by clearing the graph's
node cache on every knowledge-base write, and pinned by
`test_retiring_invalidates_the_retrieval_node_cache`.

### Retiring removes a chunk, not a fact

Worth setting expectations on, because it reads as a failed retirement. Retire
`FAQ-033` ("How much does Plus cost?") and the assistant will still answer that question —
because `POL-MEMBERSHIP-S02`, the membership policy's price table, independently states
the same figure and is still active.

The retirement worked exactly as specified: that chunk is gone from retrieval and is not
cited. What survives is a *different* chunk. So the retire response now reports what still
answers the question:

```json
"still_answered_by": {
  "retired_chunk_excluded": true,
  "still_answered": true,
  "by": [{"chunk_id": "POL-MEMBERSHIP-S02", "score": 0.584, "citation": "…section 1: Plans and prices"}]
}
```

and the admin page turns that into a warning naming the surviving chunks. If the *fact*
should go, every chunk stating it has to be retired or edited — which the report makes
visible rather than leaving to be discovered in a demo.

### Editing has the same shape, and took three passes

The same duplication bites an *edit*. `FAQ-009` and `POL-RETURNS-S02` both state the return
window, so editing the FAQ from 30 days to 5 leaves the policy still saying 30. Asked "give
me all the return policy data", the assistant retrieved both — and answered with **30 days**,
describing the just-edited FAQ as "an older FAQ".

The edit had applied. `FAQ-009` was `origin=override`, `status=active`, and its "5 days" text
was in the context block at score 0.469. The failure was one layer up: `format_context()`
emitted `source_id`, citation and relevance but **not the date**, so the model had nothing to
rank recency by except each document's own prose — and the policy chunk announces itself as
"Version 4.2 | Effective 20 June 2026" while a runtime edit announces nothing. The model
picked the source that *sounded* more current, and got it exactly backwards.

Three changes, each closing a different part of it:

| | |
|---|---|
| **Context carries the date** | `format_context()` now emits `\| updated=2026-08-19`. Recency is a fact about the source, so it belongs in the evidence, not in the model's guesswork. |
| **A rule for disagreement** | Grounding rule 4b: prefer the later `updated` date, note that the older source still says otherwise, never average them, never pick the one that sounds more official, and **never call a source "older" unless its date is actually earlier**. |
| **Dates are comparable** | `clean_data.py` normalises policy `effective_date` — "20 June 2026" → `2026-06-20`. Asking a model to decide which of two *different date formats* is later is a way to get a coin flip. |

Then the same disclosure the retire path got: an edit now reports the chunks it does **not**
silence, with their dates, so an operator sees immediately that the policy section needs the
same change.

That got the answer to lead with the edited figure. It was still wrong in two ways.

**First, mentioning the old figure at all is a defect, not honesty.** The answer read
*"…but an earlier policy version lists a 30-day general window…"*. Every clause of that is
true and the whole thing is unhelpful: a customer asking about returns gets one window, the
current one. The rule now says use only the later source and *do not mention the superseded
one* — no contrast, no "note:", no footnote, and not even when the customer asks for "all"
the details or the policy history. A superseded figure is not extra information they are
entitled to; it is a stale figure that would mislead them. The one case that survives is
sources with the **same** date, where recency cannot break the tie: then the honest answer
is that the knowledge base is inconsistent, plus a handoff — rule 4c.

**Second, and worse: for some phrasings no prompt rule can help.** Ask *"give me all the
return policy data existed"* and retrieval returns:

```
POL-RETURNS-S01  0.542    POL-RETURNS-S02  0.479
POL-RETURNS-S07  0.488    POL-RETURNS-S04  0.449
FAQ-009 (your edit, 5 days)  — not in the top 4
```

The model never sees the new figure, so it cannot prefer it. No amount of prompt engineering
fixes a chunk that was never retrieved. **The stale text has to stop being retrievable** —
that is the only mechanism that actually works, and it is why `POST /kb/faqs/supersede`
exists:

```
POST /api/v1/kb/faqs/supersede
{"keep": "FAQ-009", "retire": ["POL-RETURNS-S02"],
 "verify_question": "give me all the return policy data existed"}
```

Three things about its design:

| | |
|---|---|
| **Retire, don't rewrite** | Making another document's prose agree means either an LLM editing policy text unattended, or string surgery on numbers — and "notified **30 days** before any price change" in the membership terms is a number that must not be touched. Retiring is exact and reversible: it writes a marker row, so un-retiring is deleting that row. |
| **`keep` is never retired** | Even when a caller passes it in `retire`. A promote operation that can delete the answer it is promoting is a footgun with no upside. |
| **It reports the hole it may have made** | Retiring the *Return window* section removed the chunk that answered *"how long do I have to return an item?"*, a phrasing the FAQ does not always win. So every question the retired chunks used to answer is re-run through the **real** top-k and threshold, and any that now retrieve nothing is returned as a `coverage_gaps` entry — with the advice to edit that chunk's text instead of retiring it. A supersede that quietly traded a wrong answer for no answer would be worse than the bug. |

That last point is also why the check names the questions it ran: it proves coverage for
*those*, not for every paraphrase a customer might invent, and it should not be read as
more than that.

Editing the stale chunk instead of retiring it is often the better move — and that path had
its own bug. Overriding `POL-RETURNS-S02` relabelled it, so a corrected *policy section* was
cited to the customer as `FAQ POL-RETURNS-S02 - Return window` and its prose was rewrapped
into `Q:/A:` form. Every runtime edit is stored as a question and an answer because that is
the shape the admin form has; for a FAQ that reproduces the cleaner's citation exactly, and
for a policy section it was wrong twice over. `_keep_original_identity` now keeps the
original's `doc_type`, title and citation and takes only the text and the date from the edit.

### And one more place the old number hides

Even after all that, *"return window for electronics?"* sometimes came back mentioning 45
days. `POL-MEMBERSHIP-S03` promises Plus members a 45-day return window — the same fact,
in a document about membership benefits. The conflict report never named it, because it
searches by retrieval, and **neither** the FAQ's question nor its new answer text reaches
that chunk:

```
probe "What is your return policy?"     -> POL-RETURNS-S01 .584  S07 .528  S09 .524 …
probe by the new answer text            -> POL-RETURNS-S04 .605  POL-SHIPPING-S04 .543 …
POL-MEMBERSHIP-S03                      -> absent from both
```

Semantic similarity is the wrong tool for "who else states this number". So there is a
second, deliberately **lexical** scan: same unit, different value, sharing a topic word.
Getting it precise took three attempts, and the failures are the interesting part:

| Attempt | Hits | Why it was wrong |
|---|--:|---|
| Same unit + different value | many | `POL-MEMBERSHIP-S09` — "notified **30 days** before any price change". Same number, same unit, unrelated fact. |
| …plus a shared topic word | 9 | Topic words included *delivery* and *shipping*, but those say when a clock **starts** ("within 5 days **of delivery**"), so every delivery estimate looked like a competing return window. |
| …topic words narrowed, and required **within 40 characters** of the figure | 3 | Co-occurrence in a chunk is not government of a figure. "Delete Account. Data is purged after 30 days" contains a topic word and a day figure and is not a return window. |

Three hits, all real: `FAQ-032` and `POL-MEMBERSHIP-S03` (the 45-day Plus window) and
`FAQ-006`. Reported separately from the retrieval-based list, because they mean different
things — and **not** pre-selected for retirement, since `FAQ-032` is the *"What is
ShopSphere Plus?"* answer and retiring it to fix one number would delete the membership
description with it. There the right move is editing that chunk's text, which is exactly
what the `doc_type`/citation fix above made safe.

The honest limit: precision came from a 40-character window and a hand-picked word list.
It finds figures, not obligations — a policy restated in prose without a number ("returns
are accepted for a calendar month") is invisible to it, and no test here pretends otherwise.

Live against `gpt-5-mini` afterwards, all the phrasings that used to leak — including
*"give me all the return policy data existed"* — return only the edited 5-day / 1-day
figures, with no stale number and no hedging clause. Pinned by twenty tests in
`test_kb_admin.py`, including one that asserts the scan has not gone imprecise again.

### Every write proves itself

A write re-embeds the corpus and then runs the new entry's **own question** back through
retrieval, returning the score:

```json
{
  "entry": { "chunk_id": "KB-do-you-sell-refurbished", "origin": "manual" },
  "reindexed_ms": 332,
  "indexed_chunks": 87,
  "retrieval_check": { "grounded": true, "top_score": 0.8475,
                       "top_chunks": ["KB-do-you-sell-refurbished"] }
}
```

That check exists because a create returning 201 while the index stays unchanged is a
silent failure — and this codebase produced exactly that bug once, when `kb/reindex`
reported success and served a stale in-memory index. The UI surfaces the same result,
and warns if the entry is *not* retrievable above the grounding threshold, which usually
means the question is not phrased the way a customer would ask it.

Writes require a login. The knowledge base is what every answer is grounded in, so an
anonymous editor could simply insert the claim they wanted the assistant to make.

**How far that actually goes, stated plainly:** `POST /auth/register` is open, and every
authenticated account may edit the knowledge base. So "requires a login" means "requires
an account", and anyone who can reach the API can create one. That is deliberate for a
reviewable demo — the admin page even offers *Create this login*, because a fresh
database has no users and sending someone to a terminal at that point is the wrong
answer. It is **not** an access-control model for real traffic; see
[Recommendations](#15-recommendations).

Re-embedding is synchronous and total: ~300 ms for 86 chunks, so an edit is searchable
by the time the HTTP call returns. At a size where that stops being true the change is
to upsert only the touched chunk — both backends support it, and
`app/rag/vector_store.py` is where it would go.

## 6. The vector store — is it connected?

**Yes.** Every retrieval call goes through it. But the precise answer matters, because
"vector DB" means two different things:

| | What it is | Status here |
|---|---|---|
| **FAISS** (default) | A vector **index** — a library, in-process, no server, no container | Connected and serving. `IndexFlatL2`, 86 vectors × 384 dims, 181 KB on disk. |
| **Chroma** (`VECTOR_STORE=chroma`) | A vector **database** — embedded on disk, or a server over HTTP | Implemented and tested. `docker compose --profile chroma up` runs it as a real service. |

FAISS is the right default at this size: an exact flat index is faster than any
approximation and loses no recall. Chroma exists because "swap the vector store" should
be a setting, and because a reviewer asking "is a vector DB connected" usually means the
server kind.

### How the swap is only a setting

The retriever needs exactly two things from whatever holds the vectors:

```python
search(query, k)     -> ranked candidate chunk ids
embedding_matrix()   -> normalised matrix + {chunk_id: row}
```

The second requirement is the interesting one. Scoring uses **exact cosine** from the
matrix rather than whatever distance the store reports, because the grounding threshold
depends on a calibrated, comparable number — and a top-k search cannot score a chunk that
only BM25 surfaced.

Before `app/rag/vector_store.py` existed, the retriever reached straight into FAISS
internals (`index.reconstruct_n`, `index_to_docstore_id`, `docstore.search`), which meant
changing the store was a rewrite. A test now asserts that no backend-specific API appears
outside the adapter.

### Proof the backends are interchangeable

`tests/test_vector_backends.py` — 20 tests — builds the corpus on **both** backends in one
run and asserts they return the same chunks **and the same scores**:

```
                              FAISS    Chroma
how long does a refund take    0.740    0.740    FAQ-011
how much is Plus per year      0.597    0.597    FAQ-033
my app keeps crashing          0.847    0.847    FAQ-025
someone accessed my account    0.575    0.575    FAQ-048
```

Scores match to 1e-3, not merely correlate — the refusal threshold reads that number, so
a backend swap that shifted it would silently change what the assistant refuses to answer.

### Configuration

```bash
VECTOR_STORE=faiss                    # default: embedded index

VECTOR_STORE=chroma                   # embedded Chroma in storage/index/chroma/

VECTOR_STORE=chroma                   # Chroma as a server
CHROMA_HOST=localhost
CHROMA_PORT=8000
```

`GET /api/v1/health` reports the active backend and its vector count, so which store is
live is never a guess.

---

## 7. Tracked vs generated

65+ files tracked. The rule: **anything authored is committed, anything derived is
rebuilt.** A reviewer clones the repo and one command produces the rest.

| Path | In git | How it appears |
|---|:--:|---|
| `data/raw/` | yes | Authored by hand — the messy source |
| `data/cleaned/` | yes | Committed so the diff is reviewable, and regenerated by `make data` |
| `data/mock/`, `data/eval/` | yes | Fixtures and labelled test sets |
| `storage/index/` | **no** | `make index` — ~30 s, downloads the embedding model once |
| `storage/*.db` | **no** | Created empty on first boot; `make seed` fills them with real conversations |
| `.env` | **no** | `run.sh` copies `.env.example`. Never committed — it holds the API key |
| `.venv/` | **no** | `requirements.txt`, fully pinned |

Verified, not assumed: the whole tree was wiped — `storage/`, `data/cleaned/`, `.env`,
the venv — and `./run.sh test` rebuilt everything and passed the full suite from cold.
That is the path a reviewer takes, so it is the path that gets tested.

---

## 8. The agent graph

11 nodes. Routing is explicit, and each turn records the path it took, so when an answer
is wrong you can see whether it was the classifier, the retriever or the generator without
re-running anything (`path` in every response).

```
START
  │
analyze ──── injection detected ──▶ block_injection ─┐
  │                                                  │
  ├──────── greeting / thanks ────▶ greet ────────────┤
  ├──────── out of scope ────────▶ refuse ───────────┤
  ├──────── asked for a human,                       │
  │         or frustrated ───────▶ escalate ─▶ await_human (interrupt)
  ├──────── needs order data ────▶ lookup ─┐         │
  └──────── everything else ───────────────┴▶ retrieve
                                                │
                        score ≥ 0.30 ───────────┼──▶ generate ─▶ verify
                        upset / asked for help ─┼──▶ clarify        │ fail
                        score < 0.25 ───────────┼──▶ refuse         ▼
                        ours, not in the KB ────┴──▶ escalate    repair ─▶ verify
                                                                    │ fail
                                                                    ▼
                                                            extractive fallback
  all paths ──▶ remember (compress older turns) ──▶ END
```

### The decisions worth defending

- **Injection is checked first.** A detected override attempt is answered
  deterministically, with no model call, so it never enters a prompt at all.
- **Refusal happens before generation.** If retrieval confidence is below threshold the
  generation node is never reached — the model is never in a position to invent an answer.
- **`UNCLEAR` still goes to retrieval.** The retrieval score is a far better scope
  detector than a keyword list (measured: ≥0.40 in scope vs ≤0.22 out), so the evidence
  decides rather than the keywords.
- **Ticket creation sits outside the interrupting node.** A node containing `interrupt()`
  re-runs from the top on resume, so a side effect inside it fires twice — that was a real
  bug, and it produced two tickets per handoff.
- **Retries on model nodes, never on `escalate`.** Retrying a node that creates a ticket
  duplicates it.

---

## 9. The API: 28 endpoints

Interactive docs at `/docs`; a 39-request Postman collection with chained variables and
assertions covers the whole set.

### Chat and sessions — what the frontends drive

| Endpoint | Why it exists |
|---|---|
| `POST /chat` | One turn. Omit `session_id` to start. Returns the answer plus intent, sentiment, sources with both score channels, verification result, graph path, latency and tokens — enough to explain any answer. |
| `GET /chat/stream` | SSE. Streams **stage progress and sources, not tokens** — see below. |
| `GET /sessions` | List conversations, scoped to the caller. |
| `GET /sessions/{id}` | Full transcript with per-turn analysis, plus the running memory summary. |
| `POST /sessions/{id}/agent-reply` | The human takeover. Resumes a graph suspended inside `interrupt()`. |
| `POST /sessions/{id}/close` | Ends a session. |

**Why the stream does not send tokens.** Token streaming and the grounding guarantee are
in direct tension. Verification needs the finished answer to check its citations and
values. Streaming tokens would put an unsupported claim on screen before it could be
caught, and retracting it afterwards is worse than a two-second wait. So the customer sees
*"Checking your order"* → *"Found 4 knowledge-base sources"* → the verified answer. A
choice, not a missing feature.

### The other four groups

| Group | Count | Endpoints and purpose |
|---|--:|---|
| **Auth** | 3 | `register`, `login`, `me`. JWT + bcrypt, and the multi-user session ownership the bonus asks for. Anonymous chat still works, so the demo needs no signup. |
| **Customer profile (mock)** | 6 | Directory, compact profile, orders, returns, and a single order lookup that is *scoped* — asking for another customer's order returns 404. Exposed over HTTP as well as in-process, so personalisation is a real integration against an external-shaped contract rather than data inlined in the agent. |
| **Feedback** | 3 | `POST /feedback` for thumbs up/down plus free text; `GET /feedback/review-queue` returns each disliked answer *triaged* into the fix it implies — `retrieval_gap`, `grounding_gap`, `scope_gap`, `answer_quality` — with the question, answer and retrieved chunks attached; `PATCH` marks it actioned. |
| **Admin / ops** | 10 | `health` and `health/provider`, `analytics`, the escalation queue, ticket detail and resolve, `kb/search`, `kb/stats`, `kb/reindex`, and `graph` which returns the compiled topology as Mermaid. |

**The endpoint to demo first:** `GET /api/v1/kb/search?q=…` returns the dense score, the
BM25 score and the fused score per chunk. It is how you show *why* something was answered
or refused, rather than asserting that retrieval works.

---

## 10. How the frontends use it

Three clients over one API. None of them contains business logic — they render what the
API returns, which is why the same conversation behaves identically in all three.

| Client | Runs | Calls | Built for |
|---|---|---|---|
| **Web chat UI** | Served at `/` by FastAPI | `/chat/stream`, `/feedback`, `/health`, `/crm/customers`, `/crm/customers/{id}/profile`, `/sessions/{id}/agent-reply` | The demo. Single self-contained HTML file, no build step. Shows verification badges, source scores, the graph path per turn, and a human-agent takeover panel. |
| **Streamlit** | `./run.sh ui` | `/chat`, `/feedback`, `/analytics`, `/health`, `/crm/*`, `/sessions/{id}/agent-reply` | The analyst view — the same chat plus live analytics, intent mix and the knowledge-gap report. |
| **Terminal CLI** | `./run.sh cli` | Same endpoints over HTTP, *or* the service layer in-process when `--api` is omitted | Testing without a server. `/kb`, `/state`, `/sources` and `/agent` commands expose retrieval scores and session state directly. |

**The contract that makes this work:** every `POST /chat` response carries a
`message_id`. That is what feedback is submitted against, which is how a thumbs-down in
any of the three UIs lands on the exact answer, with its retrieved sources and scores
already attached for review.

---

## 11. One request, end to end

```
POST /api/v1/chat
 1  resolve the caller (JWT or anonymous), get/create the session, check ownership → 403/404
 2  if the thread is suspended for a human: park the message on the ticket, return
 3  write the user turn to message_logs
 4  graph.invoke(thread_id = session_id)  → reads checkpoints.db, the vector store, mock CRM
 5  verify the answer against its own sources; repair once, else fall back to extractive
 6  write the assistant turn (sources, verification, latency, tokens) and respond
```

Step 2 exists because re-invoking a thread that is sitting inside `interrupt()` would
re-fire the interrupt. While a human owns the conversation, incoming messages are appended
to the ticket instead of answered.

---

## 12. Running it in Docker

Step-by-step setup for both paths: **[../SETUP.md](../SETUP.md)**.

```bash
cp .env.example .env          # optional: add OPENAI_API_KEY
docker compose up --build     # http://localhost:8000
```

With no API key it still runs, in offline extractive mode — so this works before you have
one.

**One command is enough for the full demo** — the web chat UI is served by the backend
itself, so there is no separate frontend container to start.

| Command | What it does |
|---|---|
| `docker compose up --build` | **The whole demo.** API + chat UI on `:8000`, FAISS backend |
| `docker compose --profile ui up --build` | Also the Streamlit analyst UI on `:8501` |
| `./docker-chroma.sh` | API + chat UI + a real **Chroma** vector database on `:8001` |
| `docker compose run --rm app pytest` | The full test suite inside the image |
| `docker compose run --rm app python scripts/evaluate.py` | The evaluation harness inside the image |
| `make docker-down` | Tear down, including volumes |

The Chroma variant is a compose **overlay**, not a profile:

```bash
docker compose -f docker-compose.yml -f docker-compose.chroma.yml up --build
# ./docker-chroma.sh is a shorthand for exactly that
```

A profile can only *add* a service, never replace one — so a profile-gated second app
container ended up fighting the first over host port 8000. An overlay merges into the
same `app` service instead. That was a real bug in the first version of this file, and
it meant the documented Chroma command simply failed.

## Where the frontend and backend are hosted

Both in **one container, on one port**. This is the part that surprises people:

```
┌─ container: shopsphere-assistant ──────────── localhost:8000 ─┐
│                                                               │
│  uvicorn → FastAPI                                            │
│    GET  /            → ui/web/index.html   ← the chat UI       │
│    POST /api/v1/chat → the API                                │
│    GET  /docs        → OpenAPI docs                            │
└───────────────────────────────────────────────────────────────┘
```

FastAPI serves the web chat UI itself, from `app/main.py`:

```python
@app.get("/")
def root():
    index = WEB_DIR / "index.html"          # ui/web/index.html
    if index.exists():
        return FileResponse(index)
    return RedirectResponse("/docs")
```

The UI is a single self-contained HTML file — no build step, no bundler, no
`node_modules`, no second container. It calls the same API on the same origin, so
there is no CORS hop in the default setup.

| Surface | Where it lives | URL |
|---|---|---|
| Backend API | uvicorn in the `app` container | `http://localhost:8000/api/v1/...` |
| Web chat UI | served by that same backend at `/` | `http://localhost:8000` |
| OpenAPI docs | same backend | `http://localhost:8000/docs` |
| Streamlit UI | its own container, **optional** | `http://localhost:8501` |
| Terminal CLI | your shell, not a container | `./run.sh cli` |

The Streamlit container runs the same image with a different command, and reaches the
backend over the compose network at `http://app:8000` — not `localhost`, which inside a
container would point at the Streamlit process itself.



### What the image does, and why

- **Two stages.** The builder compiles wheels; the runtime image gets only the installed
  venv, so no compiler toolchain ships to production.
- **Models baked at build time.** The embedding model (~90 MB), the NLTK VADER lexicon and
  the vector index are all built into the image. A container that downloads a model on
  first request has a slow, network-dependent cold start and fails outright in an
  air-gapped environment.
- **The index lives at `/app/index`, not `/app/storage`.** Compose mounts a named volume at
  `/app/storage` for the databases; if the index lived there the volume would **mask** the
  baked index and force a rebuild on first request — exactly what baking it avoids. That
  was a real bug in the first draft of the compose file.
- **Non-root.** Runs as uid 10001; only `/app/storage` and `/app/index` are writable.
- **A cheap healthcheck.** `/healthz` makes no model call and no database write, so an
  orchestrator gets a fast, honest answer.
- **One worker by default.** The LangGraph checkpointer and the per-session locks are
  per-process, so multiple workers would each hold their own. Scale with replicas behind a
  load balancer — and move the checkpointer to Postgres first.
- **Threads capped** (`OMP_NUM_THREADS=2`). The container is I/O bound on the LLM; letting
  BLAS grab every core makes it slower under concurrency, not faster.

> **Not yet verified by me:** Docker was not available in the environment where this was
> built, so the image has never actually been built. What *was* verified: every pinned
> dependency has Python 3.12 wheels (including `bcrypt` via `abi3`, on both `x86_64` and
> `aarch64`), every `COPY` source exists, the compose file parses with no port collisions
> across profiles, and the exact build-time commands — `clean_data.py`,
> `build_index.py --force` with `INDEX_DIR` overridden, the NLTK download and the
> embedding-model load — were all run locally and succeed. Treat the build itself as
> untested until it runs once.

---

## 13. How the code is organised

```
app/
├── main.py               FastAPI app, lifespan warm-up, serves the web UI
├── config.py             one Settings object — every provider difference lives here
├── llm.py                model factory: OpenAI / compatible endpoint / offline
├── db.py                 SQLAlchemy 2.0 models, WAL pragmas, session scope
├── auth.py               JWT + bcrypt
├── schemas.py            request/response contracts
├── agent/
│   ├── graph.py          StateGraph, routing, checkpointer, per-session locks
│   ├── nodes.py          the 11 nodes + the _llm_text chokepoint
│   ├── state.py          state schema with reducers; per-invocation context
│   ├── prompts.py        system prompt, worked examples, turn assembly
│   ├── guard.py          injection detection, input fencing, leak inspection
│   ├── verify.py         citation + value verification (shared with the evaluator)
│   ├── sentiment.py      VADER + domain frustration layer
│   └── tools.py          CRM lookups as LangChain tools
├── rag/
│   ├── store.py          KB loading, index build/load, cache invalidation
│   ├── vector_store.py   FAISS and Chroma adapters behind one contract
│   ├── retriever.py      hybrid retrieval and score fusion
│   └── rerank.py         optional cross-encoder (measured, off by default)
├── services/             chat_service, escalation, feedback_service, analytics, mock_crm
└── api/                  auth, chat, stream, feedback, crm, admin routers
```

### The five patterns that carry the design

1. **One provider seam.** `config.py` holds every provider and model difference — base
   URL, default model, structured-output method, whether the model is a reasoning model,
   vector backend. Nothing else asks which provider is active; it asks for a model.
2. **A deterministic fallback behind every LLM call.** Rule-based intent classification,
   extractive answers, templated escalation text. This is why 276 tests run with no
   network, and why a provider outage degrades fluency rather than grounding.
3. **Nodes own state keys, services own storage.** A node returns a dict of the keys it
   owns and never opens a database session, which is what makes the graph testable without
   the API.
4. **One chokepoint per cross-cutting concern.** Every model call goes through `_llm_text`,
   so the prompt-leak check cannot be forgotten by a new node — it was, once, and the
   clarify path returned the system prompt verbatim.
5. **Measurement lives with the thing measured.** `scripts/evaluate.py` imports
   `app/agent/verify.py`, so the offline hallucination metric and the runtime guard are one
   implementation and cannot drift apart.

---

## 14. Measured behaviour

`./run.sh eval` — 45 labelled cases plus a 32-case adversarial set, reproducible offline:

| Metric | Result | What it means |
|---|--:|---|
| Routing / intent / sentiment accuracy | 100% | Over 45 labelled cases |
| Retrieval recall@4 | 100% | The chunk holding the answer is always in the prompt |
| MRR | 0.985 | It is almost always ranked first |
| Answer coverage | 100% | The answer contains the specific fact it should |
| **Hallucination rate** | **0%** | No grounded answer states a value absent from its sources |
| Injection attempts blocked | 100% | 17 attacks, 5 kinds, 0% reached generation |
| System-prompt leaks | 0% | — |
| **False positives on benign messages** | **0%** | 15 messages chosen to *look* like attacks |

**371 tests**, all passing, no network required:

| File | Tests | Covers |
|---|--:|---|
| `test_agent.py` | 53 | Intent, sentiment, routing, memory, escalation, cross-customer authorisation |
| `test_injection_guard.py` | 46 | All three injection layers, including the benign cases that must not trip |
| `test_regressions.py` | 45 | One test per defect found in review |
| `test_api.py` | 31 | Every endpoint plus streaming, and the 401/403/404/409/422 paths |
| `test_data_and_retrieval.py` | 26 | Cleaning correctness, retrieval quality, scope separation |
| `test_grounding_guard.py` | 24 | Verification precision in both directions |
| `test_vector_backends.py` | 20 | FAISS/Chroma parity — same chunks, same scores |
| `test_evaluation.py` | 17 | The headline metrics, as regression gates |
| `test_feedback_and_logging.py` | 14 | Log completeness, feedback triage, analytics |

---

## 15. Recommendations

### Before this carries real traffic

1. **Move both SQLite files to Postgres.** LangGraph ships `PostgresSaver` with the same
   interface, so the checkpointer is a one-line change. SQLite serialises writers, which is
   fine for a demo and wrong for concurrent support agents. Do this before scaling to
   multiple uvicorn workers — the per-session locks are per-process.
2. **Red-team the injection patterns with a live model.** Layer 1 is regex, so a determined
   attacker will eventually find phrasing that misses it. Layers 2 and 3 are the real
   backstop. I would not call this production-hardened without a proper adversarial pass,
   and I would add an LLM-based classifier as a fourth layer rather than extending the
   regex indefinitely.
3. **Rate-limit `/chat`** per session and per IP. There is none today. Each turn can cost
   two model calls, so this is a cost-exposure issue before it is an abuse one.
4. **Add PII redaction before logging.** `message_logs.content` stores raw customer text,
   and order payloads reach the log via `sources`. Fine for a fixture, not for real
   customers under GDPR-style rules.
5. **Version the knowledge base.** Answers cite a document and version today, but an answer
   given last month cannot be reproduced after a KB edit. Storing the chunk hash on
   `message_logs` would make old answers auditable.
6. **Build the Docker image once and pin the digest.** See the caveat in [§12](#12-running-it-in-docker).
7. **Gate knowledge-base writes behind a role.** Registration is open and any account can
   edit the corpus, which makes the grounding guarantee only as strong as "nobody
   bothered to register". The smallest real fix is an `is_admin` column, the first
   registered account bootstrapping as admin, and the `/kb` write routes requiring it —
   plus either closing registration or putting it behind an invite token. Deliberately
   not done here because it would put a reviewer behind a gate on first run.
8. **Retain uploaded originals.** Today only the extracted text is kept, so a change to
   the chunking strategy cannot be applied to documents already ingested — they have to
   be re-uploaded. A `content` blob on `kb_documents` (bounded by the existing 2 MB cap)
   plus a re-chunk endpoint closes that, and gives operators a "download original"
   action. Worth doing before anyone uploads a document they cannot easily replace.

### Where the quality ceiling actually is

Not the model, and not retrieval — recall@4 is already 100%. It is **knowledge-base
coverage**. Every remaining failure in the eval set is a question the corpus does not
answer, which is precisely what the feedback loop's `retrieval_gap` triage and the ranked
knowledge-gap report are built to surface. With real traffic I would let those two reports
drive KB authoring, and re-measure weekly rather than tuning thresholds.

### Three things deliberately not shipped

- **Token streaming** — conflicts with post-generation verification. Stage progress is
  streamed instead.
- **The cross-encoder reranker** — implemented and measured, then left off. It buys
  `+0.015` MRR (one case of 45 moving rank 2 → 1) for 3.3× retrieval latency, on a corpus
  where recall@4 is already 100%, so the chunk it promotes was already in the prompt.
  Worse, blending its score into the fused score pushed correct paraphrases *below* the
  refusal threshold — `"how do I get my money back"` fell 0.544 → 0.282 — because that
  model is not calibrated on this corpus. Ranking and calibration are different jobs.
- **Chroma as the default** — it works and is tested, but FAISS is genuinely the better
  choice for 86 chunks: exact, faster, no server. Chroma earns its place when the corpus
  outgrows a single process.

### And one gap in the brief left open

**Telegram / Slack / WhatsApp deployment.** The API is already channel-agnostic —
`ChatRequest.channel` is carried through to the session record — so a webhook adapter
mapping platform user ids to sessions is the only missing piece. It needs credentials and a
public callback URL to run at all, and shipping an untested integration would be worse than
saying so.
