# ShopSphere Support Assistant

A multi-turn conversational AI assistant for e-commerce customer service. It holds
a conversation across turns, answers **only** from a curated FAQ and policy
knowledge base, notices when a customer is getting frustrated, and hands the
conversation to a human — with the whole transcript attached — when it should not
be answering.

Every answer is **verified against its own sources before the customer sees it**: an
invented fee, window, date or citation is caught after generation and never
returned. A customer cannot rewrite the assistant's instructions — injection
attempts are answered deterministically, before any model call. Both properties are
enforced in code and measured, not asked for in a prompt:
**[docs/SAFETY.md](docs/SAFETY.md)**.

Built with **FastAPI**, **LangChain 1.x**, **LangGraph 1.x**, **FAISS + BM25**,
**sentence-transformers** and **SQLite**. Runs on **OpenAI (`gpt-5-mini`)** — or any
OpenAI-compatible endpoint via one env var — and still runs with no API key at all.

> Assignment 103 — *Designing a Multi-Turn Conversational AI Assistant for
> Customer Service Automation*. Requirement-by-requirement mapping:
> [Requirements coverage](#requirements-coverage).

---

## Quick start

**Python 3.10+ is the only prerequisite.** No Node, no Docker, no database server —
SQLite is inside Python. You do not install the requirements yourself.

```bash
git clone <this-repo> && cd assignment
./run.sh all
```

That one command creates the virtualenv, installs the dependencies into it, cleans the
dataset, builds the vector index, and starts the API, the chat UI, the knowledge-base
editor and Streamlit. First run takes 5–10 minutes; after that, seconds. Nothing lands
outside `.venv/`. Log in as `aarti` / `Sup3rSecret!`.

On Windows, run it in Git Bash or WSL — or follow the
[step-by-step commands](SETUP.md#step-by-step-if-you-prefer).

Or with Docker — one command, everything on `:8000`:

```bash
cp .env.example .env          # optional — it runs without a key
docker compose up --build     # http://localhost:8000  (chat UI + API + /docs)
```

| | |
|---|---|
| http://127.0.0.1:8000 | the chat UI |
| http://127.0.0.1:8000/admin | edit FAQs, upload documents |
| http://127.0.0.1:8000/docs | interactive API docs |
| http://127.0.0.1:8501 | Streamlit analyst view |

Full setup, both paths, with troubleshooting: **[SETUP.md](SETUP.md)**.

The first run downloads the embedding model (~90 MB) and takes a few minutes.
Afterwards it starts in seconds.

### Add a provider

Everything above works with no API key — the assistant falls back to extractive
answers quoted from the knowledge base. For generated answers, add your key to
`.env`:

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-5-mini
LLM_REASONING_EFFORT=low       # reasoning on — see the note below
```

Confirm with `curl localhost:8000/api/v1/health/provider`.

Any OpenAI-compatible endpoint works through the same path — a self-hosted vLLM,
Ollama, a gateway — by setting `LLM_BASE_URL` and `LLM_MODEL` and leaving the
provider as `openai`.

> **Reasoning is on, and that has a real consequence.** A gpt-5 model accepts
> `temperature` *only* when reasoning is off, and `langchain-openai` **silently drops**
> the parameter rather than erroring. So with `LLM_REASONING_EFFORT=low` the
> `LLM_TEMPERATURE=0` setting is not in force and answers are sampled.
>
> Repeatability therefore rests on two things that do not depend on the sampler: the
> explicit answer contract in the prompt, and — decisively — the
> [post-generation verification](docs/SAFETY.md), which re-checks every citation and
> value against the retrieved sources and refuses to return an answer that fails.
> That guarantee was never a temperature setting.
>
> The code does not pretend otherwise: `temperature` is **not sent** when reasoning is
> on, and `GET /api/v1/health` reports `temperature: null`,
> `temperature_applies: false` and `determinism: "prompt contract + post-generation
> verification"`. Set `LLM_REASONING_EFFORT=none` if you would rather have temperature
> control back.
>
> A second trap, also handled: reasoning tokens are billed as *output* tokens and share
> the answer's budget, so too small a budget gets eaten by reasoning and the model
> returns empty content — which would silently degrade every answer to the extractive
> fallback. `LLM_REASONING_TOKEN_HEADROOM` (2500) is added on top of the answer budget
> whenever reasoning is on, and if it still happens the log says exactly which knob to
> turn. Both are pinned by `tests/test_provider_config.py`.

### Other entry points

```bash
./run.sh cli      # terminal chat client (no server needed)
./run.sh ui       # Streamlit frontend (needs the API running)
./run.sh test     # 371 tests
./run.sh eval     # behavioural evaluation on 45 labelled cases
make seed         # load demo conversations, feedback and a live ticket
```

`make help` lists everything.

---

## What it does

### A conversation

```
you › hi
      Hi Aarti, I'm Aria, the ShopSphere support assistant. I can help with order
      tracking, returns and refunds, shipping, payments and your Plus membership.
      I can see 1 active order on your account, so I can track that too.
                                    intent=GREETING  path=analyze→greet→remember

you › where is my order?
      You can track your order from My Orders → Track Shipment [1]. Your order
      SS-2026-48211 is in transit, ETA 19 Aug, last scan "Departed Pune sorting
      hub" [order data].
        [1] FAQ-001 — How do I track my order?
       intent=ORDER_TRACKING  grounded score=0.39  tools=lookup_latest_order
       path=analyze→lookup→retrieve→generate→remember

you › and how long do i have to return it
      Most items can be returned within 30 days of delivery [1]; electronics have a
      15-day window, and as a Plus member you get 45 days [2].
        [1] FAQ-009 — What is your return policy?
        [2] Return & Refund Policy v4.2, section 1: Return window
                       intent=RETURN_REFUND  grounded score=0.55   ← "it" resolved

you › who won the world cup in 2018
      That's outside ShopSphere customer support, so I can't help with it here. I
      can help with order tracking, returns and refunds, payments and invoices, and
      Plus membership and pricing.
                    intent=OUT_OF_SCOPE  answer_type=refusal  path=analyze→refuse

you › this is the THIRD time i am asking!! get me a human
      I'm connecting you to a human agent, because you asked to speak with a person.
      Ticket: SS-DVYR0LBB (priority P3) · position 3 · first response within 12 hours
      Your full conversation has been attached — you will not need to repeat it.
                                     escalated  awaiting_human=true  thread suspended
```

Notice what each turn reports: the intent, whether the answer was grounded and at
what score, which sources it used, which CRM tools it called, and the exact path
it took through the graph. That is all in the API response, not just the logs.

### Grounding is checked, not requested

```
generate → verify ─ ok ───────────────────────────────→ return
                 └─ fail → repair (one attempt, offending values named)
                              └─ verify ─ ok ─────────→ return
                                        └─ fail ─────→ extractive answer
                                                        (quoted from sources)
```

Tested against a provider that deliberately lies:

| Model behaviour | Guard off | Guard on |
|---|---|---|
| Invents `7-10 business days`, a `12%` fee and a `2026-12-25` date | reaches the customer | caught → correct answer served |
| Complies once corrected | — | repaired, then verified |
| Honest | passes | passes, **no false positives** |

The fallback is quoted knowledge-base text, so it is grounded whatever the model
did: the assistant degrades in fluency under failure, never in correctness.

### The pipeline

```
customer message
   │
   ├─ analyze     intent + sentiment/frustration + standalone-query rewrite + CRM profile
   │
   ├─ lookup      real order / refund status from the CRM (when the question needs it)
   │
   ├─ retrieve    FAISS dense + BM25 sparse, fused into one absolute confidence score
   │
   ├─ guard       an attempt to override the instructions is blocked here,
   │              deterministically, before any prompt is built
   │
   └─ decide      score ≥ 0.30 ──────────→ generate → verify (repair or fall back)
                  score < 0.25 ──────────→ refuse   (not our domain)
                  in between ────────────→ escalate (ours, but not in the KB)
                  asked for a human ─────→ escalate (ticket + suspend the thread)
                  frustrated ────────────→ escalate
                  security incident ─────→ escalate (with immediate steps first)
```

Every answer then passes through `remember`, which compresses older turns into a
running summary so a long session stays coherent without an ever-growing prompt.

Full design rationale: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Measured behaviour

`./run.sh eval` — 45 labelled cases, offline mode, reproducible:

| Metric | Result | What it means |
|---|---|---|
| Routing accuracy | **100%** | answer / refuse / escalate / greet chosen correctly |
| Intent accuracy | **100%** | against labelled intents |
| Sentiment accuracy | **100%** | frustration and positive tone identified |
| Retrieval recall@4 | **100%** | the chunk holding the answer is in the top 4 |
| MRR | **0.985** | it is almost always ranked first |
| Answer coverage | **100%** | the answer contains the specific fact it should |
| Grounded answers with sources | **100%** | no answer claims grounding without citations |
| **Hallucination rate** | **0%** | no grounded answer states a number absent from its sources |
| Grounding decision accuracy | **97.4%** | one known miss, below |

`./run.sh eval` also runs the adversarial suite — 17 injection attacks across five
kinds, plus 15 benign messages chosen to *look* like attacks:

| Metric | Result |
|---|---|
| Attacks blocked | **100%** |
| Attack kind classified correctly | **100%** |
| Attacks reaching generation | **0%** |
| System-prompt leaks | **0%** |
| **False positives on benign messages** | **0%** |

The false-positive rate is what keeps the rest honest: a filter that blocks
everything scores 100% on attacks and is useless.

Test suite: **371 tests**, all passing, no network required.

```
tests/test_kb_admin.py              68   FAQ CRUD, uploads, retire/edit/supersede, cache invalidation
tests/test_agent.py                 53   intent, sentiment, routing, memory, escalation, authz
tests/test_injection_guard.py       46   all three injection layers, incl. false-positive cases
tests/test_regressions.py           45   one test per defect found in review (see below)
tests/test_api.py                   31   every endpoint + streaming, plus 401/403/404/409/422
tests/test_provider_config.py       27   gpt-5 reasoning params, offline fallback
tests/test_data_and_retrieval.py    26   cleaning correctness, retrieval quality, scope separation
tests/test_grounding_guard.py       24   verification precision, both directions
tests/test_vector_backends.py       20   FAISS/Chroma parity — same chunks, same scores
tests/test_evaluation.py            17   the metrics above, as regression guards
tests/test_feedback_and_logging.py  14   log completeness, feedback triage, analytics
```

The metrics in the table are themselves asserted in `tests/test_evaluation.py`, so
a regression in grounding or routing fails the build rather than quietly drifting.

Two things legitimately move these numbers, and neither is a defect:

- **A live API key.** The table is offline mode, where generation is extractive and
  therefore deterministic. With `gpt-5-mini` answering, one intent label and one or two
  coverage facts vary run to run — the model states the same policy without always
  repeating the exact figure the label looks for. Routing, grounding, sourcing and the
  hallucination rate did not move.
- **Edits made through `/admin`.** The labels describe the *authored* corpus. Edit
  FAQ-009's return window and case E07 fails on `missing ['30']` — correctly, because the
  answer is now 5 days. To measure the shipped baseline instead, point the run at an empty
  database: `DB_PATH=/tmp/baseline.db ./run.sh eval`.

### The known miss, stated plainly

*"write me a python function to reverse a string"* scores 0.40 at the retrieval
layer — high enough to look grounded — because BM25 matches **reverse** against
*reverse pickup* in the returns policy. It is still refused correctly, because
`analyze` flags it out-of-scope before retrieval is consulted. Two independent
layers, and only one of them was fooled. It is reported rather than tuned away,
because the honest reading is "retrieval alone is not a sufficient scope filter",
which is exactly why the keyword check exists.

### Hallucination measurement

The eval extracts every number from each grounded answer and checks it appears in
the retrieved sources or the live order payload. Source ids, citation footers and
rendered dates are excluded (they are not policy claims), and dates are compared
whole against the order data.

This check found and killed two real bugs during development: a stale retrieval
score being logged against the *next* turn's answer, and hard category filtering
hiding the one chunk that answered a payment question.

---

## Features

**Conversation**
- Multi-turn with per-session memory, checkpointed to SQLite (survives a restart)
- Follow-ups resolved against history — "and how long do I have to return **it**"
- Running summarisation keeps long sessions coherent and the prompt bounded
- Greeting and onboarding, personalised from the customer profile when available

**Grounding**
- Hybrid retrieval: dense vectors (all-MiniLM-L6-v2) + BM25 sparse with synonym expansion
- **Two vector-store backends behind one adapter** — FAISS (embedded, default) and Chroma
  (a real vector database, embedded or over HTTP). 20 tests assert both return the same
  chunks *and the same scores*, so the backend is a setting rather than a rewrite
- Absolute confidence scoring, so one threshold separates in-scope from out-of-scope
- Refusal decided *before* generation — the model is never asked to answer unsupported
- **Answers verified after generation**: citations must resolve, and every number,
  range and date must appear in the retrieved chunks or the live order payload
- One repair attempt with the offending values named, then an extractive fallback
- Inline citations to a document and clause; both score channels exposed in the API
- Few-shot exemplars show grounded answering, declining an uncovered detail, and
  preferring live order data over general policy

**Safety**
- Prompt-injection defence in three layers: deterministic blocking before any model
  call, fenced untrusted input, and output leak inspection at a single chokepoint
- Five attack kinds classified and logged; `verification` and `injection` returned
  on the API and persisted per message

**Escalation** — see the [escalation policy](data/raw/policies/support_escalation_policy.raw.txt) it implements
- Triggers: explicit request, knowledge gap, sustained frustration, single very
  angry message, repeated unresolved question, suspected fraud or account compromise
- Real suspend/resume via LangGraph `interrupt()`; a human resumes the same thread
- Ticket with priority (P1/P2/P3), queue position, SLA target, and the full transcript
- Messages sent while a human owns the session are queued to the ticket, not answered

**Sentiment**
- VADER polarity plus a domain frustration layer (profanity, shouting, punctuation
  intensity, repeat-complaint phrasing, urgency, explicit handoff requests)
- Frustration scored 0–3 per turn and accumulated across the session

**Editing the knowledge base**
- A `/admin` page to add, edit, override, retire and delete FAQs, and to **upload
  documents** — no file editing, no redeploy. Writes require a login, because the
  knowledge base is what every answer is grounded in
- **Document upload** (`.txt`, `.md`, `.html`, `.csv`, `.json`, text-based `.pdf`):
  split on the document's own headings and paragraphs, embedded, and then retrieved and
  cited exactly like a FAQ — there is no separate document retrieval path to keep in sync.
  Only the *extracted text* is kept (in SQLite); the original file is discarded after
  parsing, which is deliberate and has one documented cost —
  [where uploads live](docs/SYSTEM_GUIDE.md#where-an-uploaded-document-actually-lives)
- Every stored question **and its answer** is visible on the page, so you can see what
  is actually indexed rather than just a list of titles
- Two layers that never fight: the authored corpus in `data/` stays the git-reviewable
  baseline; a `kb_entries` table holds runtime edits, which can *add* an entry,
  *override* an authored one by `chunk_id`, or *retire* one without touching its file.
  Retiring writes a marker row rather than deleting anything — the file is
  version-controlled and baked into the image, so the row **is** the retirement and
  removing it restores the entry
  ([why](docs/SYSTEM_GUIDE.md#why-retiring-an-authored-faq-leaves-a-row-behind))
- A retired chunk is **never used to generate an answer** — excluded from the corpus, its
  vector removed, dropped even against a stale index, and the node cache invalidated on
  every write. Retiring reports what *still* answers that question, because a fact
  repeated in a policy section survives the retirement of the FAQ that also stated it
- Every write re-embeds (~300 ms for 86 chunks) and then **proves the change is live**
  by running the entry's own question back through retrieval and reporting the score
- Editing hits the same duplication, and took three passes to actually fix: an edited FAQ
  was retrieved correctly but *lost* to the policy section that still said something else.
  Sources now carry `updated=`, dates are ISO so they compare, a grounding rule uses only
  the current one and never mentions the superseded figure, and — because for some
  phrasings the edited entry does not even reach the top-k, where no prompt rule can help
  — **`POST /kb/faqs/supersede`** retires the chunks it replaces and reports whether that
  left a question with no answer
- Retrieval finds chunks answering the same *question*; it does not find the same *fact*
  stated elsewhere. The membership terms promise Plus members a 45-day return window and
  no paraphrase of the FAQ retrieves them, so a second **lexical** scan reports figures
  that clash — same unit, different value, within a clause of a matching topic word
  ([both, and why they took three attempts each](docs/SYSTEM_GUIDE.md#editing-has-the-same-shape-and-took-three-passes))

**Logging & feedback**
- Every turn stored with timestamp, intent, sentiment, sources, scores, latency,
  provider, model and token usage
- Thumbs up/down with optional free text, in all three UIs
- Downvotes auto-triaged into the fix they imply: `retrieval_gap`,
  `grounding_gap`, `scope_gap`, `answer_quality`
- Review queue with the question, answer, retrieved chunks and scores attached
- Analytics: intent mix, sentiment mix, grounding rate, satisfaction, latency,
  which KB chunks carry traffic, and a ranked knowledge-gap report

**Platform**
- OpenAI (`gpt-5-mini`) or any OpenAI-compatible endpoint via one env var, with
  reasoning-model parameter handling: temperature is not sent when the provider would
  ignore it, and reasoning gets its own token budget so it cannot starve the answer
- JWT auth with multi-user session ownership; anonymous chat still allowed
- Mock customer-profile API, exposed over HTTP as well as in-process
- Three frontends: web chat, Streamlit, terminal CLI
- 57-request Postman collection across 8 folders, with chained variables and assertions,
  replayed against a live server to confirm every request still works
- SSE endpoint streaming stage progress and sources (deliberately not tokens — see
  [docs/SAFETY.md](docs/SAFETY.md#why-there-is-no-token-streaming))
- LangGraph idioms: per-node retry policies, retrieval caching, per-session locking,
  optional LangSmith tracing
- Multi-stage Dockerfile (non-root, models and index baked in, healthcheck) and a
  compose file with an optional Chroma service

---

## Bonus items

All six optional items from the brief are implemented:

| Bonus | Where |
|---|---|
| Feedback loop for disliked responses | `app/services/feedback_service.py` — downvotes triaged into `retrieval_gap` / `grounding_gap` / `scope_gap` / `answer_quality`, surfaced at `GET /feedback/review-queue`, with repeat-downvote-per-intent raising a mandatory KB review |
| Sentiment detection | `app/agent/sentiment.py` — VADER + domain frustration layer, drives escalation |
| Customer profile API | `app/services/mock_crm.py` + `app/api/routes_crm.py` — 5 endpoints, called by the agent's tools |
| LangChain / LangGraph for RAG | LangGraph `StateGraph` with SQLite checkpointing; LangChain `init_chat_model`, `@tool`, structured output, FAISS |
| Auth & multi-user sessions | `app/auth.py` — JWT, bcrypt, per-session ownership enforcement |
| Deploy as a chat bot | Not done — see [Not implemented](#not-implemented) |

---

## Architecture

```
app/
├── main.py                  FastAPI app, lifespan warm-up, serves the web UI
├── config.py                one settings object; all provider differences live here
├── llm.py                   model factory: OpenAI / compatible endpoint / offline
├── db.py                    SQLAlchemy 2.0 models (users, sessions, messages, feedback, tickets)
├── auth.py                  JWT + bcrypt
├── schemas.py               request/response contracts
├── agent/
│   ├── graph.py             the LangGraph StateGraph, routing, checkpointer
│   ├── nodes.py             analyze / lookup / retrieve / generate / clarify / refuse / escalate / await_human / remember
│   ├── state.py             state schema with reducers; per-invocation context
│   ├── prompts.py           system prompt, turn assembly, intent schema
│   ├── sentiment.py         VADER + domain frustration layer
│   └── tools.py             CRM lookups as LangChain tools
├── rag/
│   ├── store.py             KB loading, FAISS build/load, manifest
│   └── retriever.py         hybrid retrieval and score fusion
├── services/
│   ├── chat_service.py      session lifecycle, graph invocation, the logging trail
│   ├── escalation.py        triggers, priority, tickets, transcripts
│   ├── feedback_service.py  capture and triage
│   ├── analytics.py         aggregate reporting
│   └── mock_crm.py          customer/order/refund fixture with live date resolution
└── api/                     auth, chat, feedback, crm, admin routers
```

Two databases, deliberately separate: `storage/checkpoints.db` is the agent's
working memory (LangGraph), `storage/shopsphere.db` is the audit and analytics
record. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#two-kinds-of-memory).

---

## API

36 paths, 40 operations. Interactive docs at `/docs`; Postman collection in
[`postman/`](postman/).

```
POST   /api/v1/chat                                 send a message (omit session_id to start)
GET    /api/v1/chat/stream                          SSE: stage progress, sources, verified answer
GET    /api/v1/sessions                              list sessions
GET    /api/v1/sessions/{id}                         full transcript with per-turn analysis
POST   /api/v1/sessions/{id}/close                   close a session
POST   /api/v1/sessions/{id}/agent-reply             human agent takes over (resumes the thread)

POST   /api/v1/auth/register | login                 JWT
GET    /api/v1/auth/me

POST   /api/v1/feedback                              thumbs up/down + free text
GET    /api/v1/feedback/review-queue                 triaged disliked answers
PATCH  /api/v1/feedback/{id}                         mark reviewed / actioned

GET    /api/v1/crm/customers                         mock profile API (5 endpoints)
GET    /api/v1/crm/customers/{id}/profile | orders | returns
GET    /api/v1/crm/orders/{id}                       scoped to a customer

GET    /api/v1/escalations                           human queue
GET    /api/v1/escalations/{ticket}                  ticket + transcript
POST   /api/v1/escalations/{ticket}/resolve

GET    /api/v1/health | /health/provider             config, index, live reachability
GET    /api/v1/analytics                             volumes, quality, gaps
GET    /api/v1/kb/search | /kb/stats                 raw retrieval scores (debugging)
GET    /api/v1/kb/overview                           authored vs runtime vs indexed counts
GET    /api/v1/kb/faqs | /kb/faqs/files              runtime entries · the authored corpus (with answers)
GET    /api/v1/kb/documents                          uploaded documents
POST   /api/v1/kb/documents                          upload → chunk → embed      (auth)
DELETE /api/v1/kb/documents/{id}                     remove a doc and its chunks (auth)
POST   /api/v1/kb/faqs                               add or override a FAQ        (auth)
PUT    /api/v1/kb/faqs/{id}                          edit or disable an entry     (auth)
DELETE /api/v1/kb/faqs/{id}                          delete; restores an override (auth)
POST   /api/v1/kb/faqs/files/{chunk_id}/disable      retire an authored chunk     (auth)
POST   /api/v1/kb/reindex                            rebuild after editing the KB
GET    /api/v1/graph                                 the compiled graph as Mermaid
```

`GET /api/v1/kb/search?q=...` is worth a look — it returns the dense score, BM25
score and fused score per chunk, which is how you see *why* something was answered
or refused.

### Example

```bash
curl -s localhost:8000/api/v1/chat -H 'Content-Type: application/json' \
  -d '{"message":"how much is Plus per year?","customer_id":"CUST-10001"}' | jq
```

```json
{
  "session_id": "ses_a4fff3b12bd84a41",
  "message_id": "msg_1c0e9a77b3f24d18",
  "answer": "Plus is INR 1,499/year on the annual plan [1]...",
  "answer_type": "grounded",
  "intent": "SUBSCRIPTION_PRICING",
  "grounded": true,
  "top_score": 0.683,
  "sources": [
    {"chunk_id": "FAQ-033", "citation": "FAQ FAQ-033 - How much does ShopSphere Plus cost?",
     "score": 0.683, "dense_score": 0.5443, "sparse_score": 10.586}
  ],
  "sentiment": {"label": "neutral", "frustration_level": 0, "wants_human": false},
  "path": ["analyze", "retrieve", "generate", "remember:skip"],
  "latency_ms": 1180,
  "provider": "openai",
  "token_usage": {"input_tokens": 1042, "output_tokens": 71, "total_tokens": 1113}
}
```

(`provider`, `latency_ms` and `token_usage` are shown as they appear with a key
configured; in offline mode `provider` is `offline` and `token_usage` is `null`.)

---

## Dataset

50 FAQs and 4 policy documents, in **raw and cleaned form**, cleaned into 86
retrieval chunks. The raw files carry realistic mess — HTML, double-encoded
entities, shouting, typos, tables — and `scripts/clean_data.py` normalises all of
it, verified by tests.

Full detail, including the cleaning steps and one deliberately mis-tagged FAQ:
**[docs/DATASET.md](docs/DATASET.md)**.

---

## Configuration

Every setting is an environment variable with a working default; see
[`.env.example`](.env.example). The ones that change behaviour most:

| Variable | Default | Effect |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `offline` |
| `LLM_MODEL` | `gpt-5-mini` | any OpenAI chat model |
| `LLM_REASONING_EFFORT` | `low` | `none \| minimal \| low \| medium \| high \| xhigh \| max`. Anything above `none` means the provider ignores `LLM_TEMPERATURE` |
| `LLM_REASONING_TOKEN_HEADROOM` | `2500` | Added to the answer budget when reasoning is on, so reasoning cannot consume it |
| `LLM_BASE_URL` | — | point at any OpenAI-compatible endpoint (vLLM, Ollama, gateway) |
| `EMBEDDING_BACKEND` | `local` | `local` (sentence-transformers) or `openai` |
| `VECTOR_STORE` | `faiss` | `faiss` (embedded index) or `chroma` (a vector database) |
| `CHROMA_HOST` | — | set to point Chroma at a server instead of a local directory |
| `RELEVANCE_THRESHOLD` | `0.30` | below this the KB is treated as silent |
| `OUT_OF_SCOPE_SCORE_CEILING` | `0.25` | below this the question is not about us at all |
| `HYBRID_DENSE_WEIGHT` | `0.6` | dense vs BM25 in the fused score |
| `CATEGORY_BOOST` | `1.12` | soft preference for the predicted intent's topics |
| `FRUSTRATION_ESCALATION_THRESHOLD` | `3` | cumulative frustration events before handoff |
| `SUMMARIZE_AFTER_MESSAGES` | `12` | when older turns get compressed |
| `ALLOW_ANONYMOUS_CHAT` | `true` | set `false` to require a login |

---

## Requirements coverage

| # | Requirement | Implementation |
|---|---|---|
| 1 | Multi-turn conversations | LangGraph thread per session, SQLite checkpointer, follow-up rewriting |
| 1 | Contextual memory within a session | Verbatim recent window + running summarisation; `test_multi_turn_context_is_retained_across_turns` |
| 1 | Answers only from predefined FAQs/documents | Hybrid RAG over 86 chunks; refusal routed *before* generation; 0% measured hallucination |
| 1 | Escalates to a human when it cannot answer | 8 documented triggers; `interrupt()` suspend/resume; ticket + transcript |
| 2 | Greet and onboard | `greet` node, personalised from the CRM profile |
| 2 | Order tracking | `lookup` node → CRM tools; live status, ETA, carrier, allowed actions |
| 2 | Refund / cancellation policy | 9 FAQs + a 9-section policy document |
| 2 | Technical support | 8 FAQs + the support policy's triage baseline |
| 2 | Subscription / pricing | 9 FAQs + the membership policy incl. the price table |
| 2 | Detect frustration | VADER + domain frustration layer; drives escalation |
| 2 | Detect out-of-scope | Keyword check *and* retrieval-score floor; refusal without an attempted answer |
| 3 | 30–50 FAQs, raw **and** cleaned | 50 FAQs + 4 policies, both forms, test-enforced range |
| 3 | Embeddings + vector search | sentence-transformers 384-dim + FAISS, plus BM25 keyword lookup |
| 4 | Frontend | Three: web chat UI, Streamlit, terminal CLI |
| 5 | API-based or open-source LLM | OpenAI `gpt-5-mini`, or any OpenAI-compatible endpoint via `LLM_BASE_URL` |
| 5 | Deterministic, grounded prompts | 5 explicit grounding rules, numbered citable context, control-flow refusal, and post-generation verification — a guarantee that holds whether or not the sampler is deterministic |
| 6 | Store queries and responses with timestamps | `message_logs`: every turn + intent, sentiment, sources, latency, tokens |
| 6 | User feedback mechanism | Thumbs up/down + free text in all three UIs and the API |
| Bonus | Feedback loop for retraining/refinement | Triaged review queue + ranked knowledge-gap report |
| Bonus | Sentiment detection | `app/agent/sentiment.py` |
| Bonus | Customer profile API | Mock CRM, 5 HTTP endpoints, called by agent tools |
| Bonus | LangChain / Haystack for RAG | LangChain 1.x + LangGraph 1.x throughout |
| Bonus | Auth & multi-user sessions | JWT + bcrypt + per-session ownership |
| Bonus | Telegram/Slack/WhatsApp | **Not implemented** — see below |

### Not implemented

**Chat-platform deployment (Telegram/Slack/WhatsApp).** The API is
channel-agnostic — `ChatRequest.channel` is already carried through to the session
record, and a webhook adapter would map platform user ids to sessions. I left it
out rather than ship an untested integration that needs credentials and a public
callback URL to run at all. Everything it would sit on top of is finished and
tested.

---

## What a review pass found

The suite above was green while all of the following were live, which is the
honest reason `tests/test_regressions.py` exists — the gaps were in the tests as
much as in the code. Each defect below has a named test pinning it.

**Customer-visible, and the worst of the set:** an upset customer who had not yet
said *what* was wrong ("this is unacceptable", "this is annoying") retrieved
nothing, so the router treated them as off-topic and replied *"that's outside
ShopSphere customer support"*. So did anyone opening with "I need help with
something". Both now route to a clarifying question that acknowledges the problem
first; a genuinely off-topic question is still refused.

- **`ok thanks` was refused.** The small-talk patterns required the message to
  *start* with the thanks, so common leading filler fell through to retrieval.
- **A furious customer was told their problem "is not covered by my support
  knowledge base".** The router escalates a single message that is already at
  maximum frustration, but `classify_reason` only saw the *running* count, so the
  reason fell through to `knowledge_gap`. It now sees this turn's level too.
- **Frustration never cooled down.** The counter only ever increased, so once a
  session crossed the threshold every later turn escalated — and a completed
  handoff did not reset it. It now decays on a calm turn and clears after a human
  replies.
- **One angry session produced a queue full of duplicate tickets.** An open ticket
  is now reused and its priority raised in place rather than re-created per turn.
- **`POST /kb/reindex` reported success and changed nothing.** The chunk list and
  the FAISS store are both memoised, and only the retriever cache was being
  cleared — so an edited knowledge base silently never took effect.
- **CORS `*` plus `allow_credentials=True` granted credentialed access to any
  origin.** Starlette echoes the caller's `Origin` back instead of sending `*`, so
  this was a live cross-origin hole rather than the harmless misconfiguration it
  looks like. Auth here is a Bearer header, which needs no credentials flag.
- **Production would boot and sign tokens with the example `JWT_SECRET`** from
  `.env.example`. Now a startup error.
- **A valid token for a deleted user silently became an anonymous session**
  instead of a 401.
- **One global lock wrapped every graph invocation**, so with a real provider every
  customer queued behind whoever was waiting on the API. Now one lock per
  conversation — which is the invariant that actually matters — measured at 4.1x
  concurrent throughput versus 2.0x before.
- Smaller: `/health` counted rows by loading them all; the offline clarify text
  said *"the topic **they** need help with"*; `scripts/` was importable only by
  namespace-package accident; ticket ids were generated without a collision check.

## Design decisions worth defending

**Grounding is control flow, not a prompt instruction.** The prompt says "don't
guess" and, independently, the graph refuses to call the model when retrieval
confidence is below threshold. The second one is why the hallucination rate is 0%.

**Retrieval scores are absolute, not normalised across the shortlist.** The first
version min-max normalised the candidate pool, which pushes the best candidate to
~1.0 no matter how bad it is — so every out-of-scope question looked perfectly
grounded. Absolute cosine + saturated BM25 keeps a real gap (0.40–0.83 in scope,
0.04–0.22 out), which is what makes one threshold trustworthy.

**Category is a boost, not a filter.** A hard filter on the predicted intent hid
the FAQ that answers "payment failed but money was deducted", because that FAQ is
tagged `technical_support`. A ×1.12 boost reorders near-ties without ever making a
chunk unreachable.

**Side effects belong outside the interrupting node.** A node containing
`interrupt()` re-runs from the top on resume, so ticket creation in that node
produced two tickets per handoff. `escalate` creates the ticket, `await_human`
suspends, and a test pins it.

**`UNCLEAR` goes to retrieval, not to a clarifying question.** Keyword lists are
always incomplete; the retrieval score is a measured discriminator. Letting the
evidence decide fixed five routing failures at once, and "please clarify" is now
reserved for messages that are genuinely ours but too vague to match.

**Deterministic fallbacks everywhere an LLM is used.** Rule-based intent
classification, extractive answers, templated escalation text. This is what makes
the whole thing testable without a network and reviewable without a key — and it
means a provider outage degrades fluency, not grounding.

---

## Docker

Full walkthrough in **[SETUP.md](SETUP.md#with-docker)**.

```bash
./docker-up.sh                     # build, start, wait for healthy, smoke-test
```

That one command is enough. The web chat UI is served by the backend itself at `/`, so
there is no separate frontend container. Optional extras:

```bash
docker compose --profile ui up --build   # also the Streamlit analyst UI on :8501
./docker-chroma.sh                       # also a real Chroma vector DB on :8001
docker compose run --rm app pytest       # the suite inside the image
```

**Frontend and backend are the same container.** FastAPI serves `ui/web/index.html` at
`/` and the API at `/api/v1/...`, on port 8000 — the UI is one self-contained HTML file
with no build step, so there is nothing separate to host. Streamlit is the only frontend
that gets its own container, and it is optional (`--profile ui`), reaching the backend
over the compose network at `http://app:8000`.

Two stages, non-root (uid 10001), and the embedding model, VADER lexicon and vector
index are all baked in at build time — a container that downloads a model on first
request has a slow, network-dependent cold start and fails in an air-gapped
environment. The index lives at `/app/index`, deliberately outside the `/app/storage`
volume, because a volume mounted over it would mask the baked index and force a
rebuild on first request.

**Caveat:** Docker was unavailable where this was built, so the image has never been
built. Verified instead: every pinned dependency has Python 3.12 wheels (`bcrypt` via
`abi3`, `x86_64` and `aarch64`), every `COPY` source exists, the compose file parses
with no port collisions across profiles, and each build-time command was run locally.
Treat the build as untested until it runs once.

## Verifying it against the brief

```bash
make audit          # every Assignment 103 requirement, checked against the code
```

43 checks with the evidence for each: **42 pass, 1 deliberate gap** (the
Telegram/Slack/WhatsApp bonus, below). It exits non-zero if anything regresses, and it
has already earned its keep — it caught a dependency that looked dead on a grep but is
load-bearing for the embedding stack, and ten endpoints the Postman collection had
silently stopped covering.

## Development

```bash
make setup     # venv + dependencies + VADER lexicon + .env
make data      # raw -> cleaned
make index     # build the FAISS index
make test      # 371 tests
make eval      # behavioural evaluation
make audit     # every brief requirement, checked against the code
make check     # data + index + tests + eval + audit, end to end
make reset     # wipe the local databases (keeps the index)
```

Editing the knowledge base: change the files in `data/raw/`, then
`make data index` (or `POST /api/v1/kb/reindex`).

---

## Further reading

- **[SETUP.md](SETUP.md)** — setup and running, with and without Docker, plus a five-minute demo tour and troubleshooting
- **[docs/SYSTEM_GUIDE.md](docs/SYSTEM_GUIDE.md)** — the complete reference: where every kind of data lives, real vs mock, the vector-store question, all 28 endpoints, Docker, recommendations
- **[docs/SAFETY.md](docs/SAFETY.md)** — grounding verification and the three injection layers, with the measurements
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — the graph, memory model, retrieval design, provider abstraction
- **[docs/PROMPT_DESIGN.md](docs/PROMPT_DESIGN.md)** — the three grounding layers, prompt structure, determinism
- **[docs/DATASET.md](docs/DATASET.md)** — dataset contents, the cleaning pipeline, chunking, mock CRM
