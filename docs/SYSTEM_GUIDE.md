# System guide

Answers the questions a reviewer asks first: what the architecture is, which API
surfaces exist and why, where each kind of data is stored, what is real versus
mock, and what is committed versus generated.

---

## 1. Storage: four layers, deliberately not one

| Store | Path | In git | Owns |
|---|---|:--:|---|
| Authored content | `data/raw/`, `data/cleaned/` | yes | 50 FAQs, 4 policy documents, the 86-chunk knowledge base |
| Fixtures | `data/mock/`, `data/eval/` | yes | 4 customers / 7 orders / 2 returns; 45 + 32 labelled eval cases |
| Vector index | `storage/index/faiss/` | **no** | 86 × 384 vectors (`index.faiss`) + docstore (`index.pkl`), 181 KB |
| Conversation memory | `storage/checkpoints.db` | **no** | LangGraph `SqliteSaver`, keyed on `thread_id` = session id |
| Audit + accounts | `storage/shopsphere.db` | **no** | 5 SQLAlchemy tables (below) |

Content, vectors, agent memory and audit records have different lifecycles.
Mixing them is the usual way a RAG project becomes unmaintainable.

### Is there a database? Yes — for two things

**Conversation memory** (`checkpoints.db`) is what makes turn 3 understand "it".
Written by LangGraph, survives a process restart, safe to delete.

**The audit record** (`shopsphere.db`):

| Table | Cols | Holds | Why |
|---|--:|---|---|
| `users` | 8 | username, email, bcrypt hash, `customer_id` | JWT auth, session ownership. `customer_id` points into the CRM fixture. |
| `chat_sessions` | 12 | owner, channel, status, turn count, escalated, frustration counter | One row per conversation; ownership enforced here (403 for another user). |
| `message_logs` | 21 | role, content, intent, sentiment, score, `sources`, `verification`, latency, tokens, provider | The brief's "queries and responses with timestamps", plus why the answer came out that way. |
| `feedback` | 9 | rating, comment, reason, review status, reviewer note | Thumbs up/down and the review queue. |
| `escalations` | 14 | ticket id, reason, priority, queue position, transcript JSON | Human handoff; transcript snapshotted so the customer never repeats themselves. |

### Is there a database for content or orders? No

- **The knowledge base is files.** `data/cleaned/knowledge_base.jsonl` is the source
  of truth for retrieval. FAISS holds a *derived copy* — vectors plus chunk text.
  Edit the raw files → `make data index` → the index follows.
- **Order/customer data is not in the database at all.** There is no `orders` or
  `customers` table. It is served by the mock CRM from `data/mock/customers.json`,
  exactly as a real deployment would call an external OMS.

### Two SQLite files, not one

Checkpoints are high-churn agent working memory owned by LangGraph's own schema.
The audit log is the durable record feedback, analytics and escalation transcripts
read from. One file would couple a library's migrations to reporting data, and
clearing stuck agent state would delete the audit trail with it.

---

## 2. Real vs mock data

| Data | Status |
|---|---|
| 50 FAQs + 4 policy docs | **Authored by hand**, in deliberately messy raw form so the cleaner has real work |
| Customers, orders, returns | **Mock fixture, by design** — the brief asks for a mock or real profile API |
| Users, sessions, messages, feedback, tickets | **Real rows** created at runtime; nothing faked |
| Demo conversations | **Genuinely executed** — `seed_demo.py` runs real turns through the graph rather than inserting fabricated rows |

Fixture dates are stored as offsets (`placed_days_ago`, `eta_in_days`) and resolved
at load time, so a demo months from now still shows a parcel arriving tomorrow.

---

## 3. How the FAQs are stored

```
data/raw/faqs_raw.csv          →  clean_data.py  →  data/cleaned/faqs_cleaned.json
data/raw/policies/ ×4          →                 →  data/cleaned/policies_cleaned.json
                                                 →  data/cleaned/knowledge_base.jsonl  (86 chunks)
                                                        │
                                    build_index.py  →  storage/index/faiss/  (86 × 384)
                                                        │
                                                    BM25 corpus (in memory, same JSONL)
```

Both retrieval channels read the same JSONL, so they cannot describe different
corpora. What gets embedded is question + category + answer together:

```
Q: How do i track my order?
Category: Order Tracking & Delivery Status
A: You can track your order from My Orders → select the order → Track Shipment...
```

The question line is what makes paraphrase retrieval work — "when do I get my money
back" matches it long before it matches the answer body.

---

## 4. Tracked vs generated

Authored is committed; derived is rebuilt. `storage/`, `.env` and `.venv/` are
ignored. Verified from cold: the tree was wiped and `./run.sh test` rebuilt
everything and passed 256 tests.

---

## 5. The API: 28 endpoints in six groups

| Group | Count | Purpose |
|---|--:|---|
| Chat & sessions | 6 | `POST /chat`, `GET /chat/stream` (SSE), session list/detail/close, `agent-reply` for the human takeover |
| Auth | 3 | register, login, me — JWT + bcrypt, multi-user ownership |
| Customer profile (mock) | 6 | directory, compact profile, orders, returns, scoped order lookup |
| Feedback | 3 | submit, triaged review queue, mark actioned |
| Admin / ops | 10 | health ×2, analytics, escalation queue + detail + resolve, `kb/search`, `kb/stats`, `kb/reindex`, `graph` |

`POST /chat` returns the answer **plus** intent, sentiment, sources with both score
channels, the verification result, the graph path, latency and token usage — enough
to explain any answer without re-running it.

`GET /kb/search?q=…` returns dense, BM25 and fused scores per chunk. It is how you
show *why* something was answered or refused.

**`GET /chat/stream` streams stage progress and sources, not tokens.** Verification
needs the finished answer; streaming tokens would put an unsupported claim on screen
before it could be caught. A choice, not a gap.

---

## 6. How the frontends use it

| Client | Endpoints used | Built for |
|---|---|---|
| Web chat UI (served at `/`) | `/chat/stream`, `/feedback`, `/health`, `/crm/customers`, `/crm/customers/{id}/profile`, `/sessions/{id}/agent-reply` | The demo. One self-contained HTML file, no build step. Shows verification badges, source scores, graph path, agent-takeover panel. |
| Streamlit | `/chat`, `/feedback`, `/analytics`, `/health`, `/crm/*`, `/sessions/{id}/agent-reply` | Analyst view — chat plus live analytics and the knowledge-gap report. |
| Terminal CLI | Same over HTTP, or the service layer in-process | Testing without a server; `/kb`, `/state`, `/sources`, `/agent` commands. |

No client holds business logic — they render what the API returns, which is why all
three behave identically. Every response carries a `message_id`, which is what
feedback is submitted against.

---

## 7. Request lifecycle

```
POST /api/v1/chat
 1  resolve caller (JWT or anonymous), get/create session, check ownership   → 403/404
 2  if the thread is suspended for a human: park the message on the ticket, return
 3  write the user turn to message_logs
 4  graph.invoke(thread_id = session_id)   → reads checkpoints.db, FAISS, mock CRM
 5  verify the answer against its own sources; repair once, else fall back
 6  write the assistant turn (sources, verification, latency, tokens) and respond
```

Step 2 exists because re-invoking a thread sitting inside `interrupt()` would
re-fire the interrupt.

---

## 8. Code layout

```
app/
├── main.py        FastAPI app, lifespan warm-up, serves the web UI
├── config.py      one Settings object — every provider difference lives here
├── llm.py         provider factory: OpenAI / DeepSeek / offline
├── db.py          SQLAlchemy 2.0 models, WAL pragmas, session scope
├── auth.py        JWT + bcrypt
├── schemas.py     request/response contracts
├── agent/         graph, nodes, state, prompts, guard, verify, sentiment, tools
├── rag/           store (FAISS), retriever (hybrid), rerank (opt-in)
├── services/      chat_service, escalation, feedback_service, analytics, mock_crm
└── api/           auth, chat, stream, feedback, crm, admin routers
```

Five patterns hold it together:

1. **One provider seam** — `config.py`. Nothing else asks which provider is active.
2. **A deterministic fallback behind every LLM call** — which is why 256 tests run
   with no network, and a provider outage costs fluency rather than grounding.
3. **Nodes own state keys, services own storage** — a node never opens a DB session.
4. **One chokepoint per cross-cutting concern** — every model call goes through
   `_llm_text`, so the prompt-leak check cannot be forgotten by a new node.
5. **Measurement lives with the thing measured** — `scripts/evaluate.py` imports
   `app/agent/verify.py`, so the offline metric and the runtime guard cannot drift.

---

## 9. Recommendations

**Before real traffic**

1. **Postgres for both stores.** LangGraph ships `PostgresSaver` with the same
   interface. SQLite serialises writers — fine for a demo, wrong for concurrent agents.
2. **Red-team the injection patterns with a live model.** Layer 1 is regex; a
   determined attacker will find phrasing that misses it. Layers 2 and 3 are the real
   backstop. Add an LLM classifier as a fourth layer rather than growing the regex.
3. **Rate-limit `/chat`** per session and per IP. A cost-exposure issue before an
   abuse one — each turn can cost two model calls.
4. **PII redaction before logging.** `message_logs.content` stores raw customer text.
5. **Version the knowledge base.** Store the chunk hash on `message_logs` so an answer
   given last month stays reproducible after a KB edit.

**Where the ceiling actually is** — not the model and not retrieval (recall@4 is
100%), but knowledge-base coverage. The `retrieval_gap` triage and the ranked
knowledge-gap report exist to surface exactly that; with real traffic I would let
those drive KB authoring and re-measure weekly rather than tune thresholds.

**Deliberately not shipped** — token streaming (conflicts with verification) and the
cross-encoder reranker (measured at +0.015 MRR for 3.3× latency; blending its score
pushed correct paraphrases below the refusal threshold, because it is not calibrated
on this corpus). Both documented with numbers in
[ARCHITECTURE.md](ARCHITECTURE.md#reranking-measured-then-declined).

**Open gap** — Telegram/Slack/WhatsApp. `ChatRequest.channel` already threads
through, so a webhook adapter is the only missing piece; it needs credentials and a
public callback URL to run at all.
