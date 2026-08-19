# Architecture

## Why a graph and not one large prompt

A single prompt that is told "answer from these documents, escalate if you can't,
detect frustration, and look up orders" has to be trusted to do all four at once,
every turn. When it gets one wrong there is nothing to inspect and nothing to fix
except the prompt.

Making each of those a node instead buys three concrete things:

1. **Refusal happens before generation.** If retrieval confidence is below
   threshold, the model is never asked the question at all, so it cannot invent an
   answer. Hallucination is prevented by control flow, not by asking politely.
2. **Every turn records the path it took** (`path` in the API response). When an
   answer is wrong you can see whether it was the classifier, the retriever, or
   the generator, without re-running anything.
3. **Escalation is a real suspend point.** LangGraph's `interrupt()` pauses the
   thread with the whole conversation checkpointed; a human resumes it. There is
   no "pretend handoff" that just prints a phone number.

## The graph

```mermaid
graph TD;
	__start__([start]):::first
	analyze(analyze)
	greet(greet)
	lookup(lookup)
	retrieve(retrieve)
	generate(generate)
	clarify(clarify)
	refuse(refuse)
	escalate(escalate)
	await_human(await_human)
	remember(remember)
	__end__([end]):::last
	__start__ --> analyze;
	analyze -.-> greet;
	analyze -.-> refuse;
	analyze -.-> escalate;
	analyze -.-> lookup;
	analyze -.-> retrieve;
	lookup --> retrieve;
	retrieve -.-> generate;
	retrieve -.-> clarify;
	retrieve -.-> refuse;
	retrieve -.-> escalate;
	escalate --> await_human;
	greet --> remember;
	generate --> remember;
	clarify --> remember;
	refuse --> remember;
	await_human --> remember;
	remember --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Live version: `GET /api/v1/graph`.

### Nodes

| Node | Responsibility |
|---|---|
| `analyze` | Classify intent, score sentiment and frustration, detect injection and security incidents, resolve the follow-up into a standalone query, extract an order id, load the CRM profile, reset per-turn state |
| `block_injection` | Answer an instruction-override attempt deterministically, with no model call ([SAFETY.md](SAFETY.md)) |
| `lookup` | Call the CRM/OMS tools for this customer's real order and refund status |
| `retrieve` | Hybrid FAISS + BM25 retrieval, nudged toward the intent's categories, and decide whether the evidence is sufficient |
| `generate` | Produce the answer, verify it against its own sources, repair once if it fails, else fall back to extractive |
| `clarify` | Ask for the one missing detail when the message is ours but too vague to match |
| `refuse` | Decline out-of-scope questions explicitly, redirect, offer a human |
| `escalate` | Create the ticket, attach the transcript, tell the customer what happens next |
| `await_human` | `interrupt()` — suspend the thread until an agent replies |
| `remember` | Compress older turns into a running summary and drop them from the window |

### Routing rules

From `analyze`, in priority order:

0. A detected prompt-injection attempt → `block_injection`. First, because the
   attempt must not reach a prompt at all.
1. Explicit request for a person, or `frustration_level == 3` on this message, or
   cumulative frustration at the threshold → `escalate`
2. Greeting / thanks / goodbye → `greet`
3. Detected out-of-scope → `refuse`
4. Needs this customer's own order data → `lookup` → `retrieve`
5. Everything else, including `UNCLEAR` → `retrieve`

`UNCLEAR` deliberately goes to retrieval rather than straight to a clarifying
question. The retrieval score is a much better scope detector than a keyword list
— measured separation is ≥0.40 in scope versus ≤0.22 out of scope — so the
evidence decides, and the keyword lists only need to be roughly right.

From `retrieve`:

| Condition | Route | Why |
|---|---|---|
| Suspected account compromise | `escalate` | Escalation policy §3(f): a specialist handles it even when the KB has an answer. The handoff still leads with the immediate protective steps. |
| `top_score ≥ 0.30` | `generate` | Enough evidence to answer |
| `top_score < 0.25`, and the customer is neither upset nor asking for help | `refuse` | Not about us at all |
| `top_score < 0.25`, but the customer is upset or asked for help | `clarify` | They are in the right place and simply have not said what about — telling them it is "outside our support" is the worst available answer |
| Otherwise, intent `UNCLEAR` | `clarify` | Ours, but too vague — ask before escalating |
| Otherwise | `escalate` | Ours, but the KB does not cover it → a human should |

## Two kinds of memory

They are separate on purpose:

- **Working memory** — `storage/checkpoints.db`, LangGraph's `SqliteSaver`. Keyed
  by `thread_id` (= session id). Holds the message list, the running summary and
  all per-session counters. Survives a process restart, which is what makes the
  suspend/resume handoff work across requests.
- **Audit log** — `storage/shopsphere.db`, SQLAlchemy. One row per turn with its
  timestamp, intent, sentiment, retrieved sources and scores, latency, provider
  and token usage. This is what feedback, analytics and the escalation transcript
  read from.

Bounded context: recent turns stay verbatim (`MAX_HISTORY_MESSAGES`), and once a
thread passes `SUMMARIZE_AFTER_MESSAGES` the older half is folded into a summary
and removed with `RemoveMessage`. A long session therefore stays coherent without
the prompt growing without limit.

## Retrieval

```
query ─┬─ dense: FAISS (all-MiniLM-L6-v2, 384-dim, cosine)
       └─ sparse: BM25Okapi over title + tags + body, with synonym expansion
                     │
   fused = 0.6·cosine + 0.4·(bm25/(bm25+8))
   ×1.10 if both channels found it   ·   ×1.12 if it matches the intent's category
```

Two decisions worth calling out.

**Scores are absolute, not normalised across the candidate pool.** Min-max
normalising a shortlist always pushes the best candidate to ~1.0, so
"who won the World Cup?" would look perfectly grounded purely because something
had to rank first. That was the first version, and it leaked every out-of-scope
question. Absolute cosine plus a saturated BM25 keeps a real gap between
in-the-KB (0.40–0.83) and not-in-it (0.04–0.22), which is what makes a single
threshold trustworthy.

**Category is a boost, not a filter.** Filtering on the predicted intent's
categories loses the answer when either the prediction or the chunk's own tag is
slightly off. A real example from the eval set: "payment failed but money was
deducted" is a `PAYMENT_BILLING` question, but the FAQ that answers it is tagged
`technical_support`, so a hard filter hid it entirely. A ×1.12 boost reorders
near-ties without ever making a chunk unreachable.

Exact cosine for every candidate comes from reconstructing the FAISS vectors once
at startup into a normalised matrix. FAISS still does the ANN candidate search;
the matrix exists because a top-k search cannot score a chunk that only BM25
surfaced, and at this corpus size the whole matrix is a few hundred KB.

## LangGraph configuration

| Feature | Where, and why |
|---|---|
| `RetryPolicy` | On every node that calls the model (3 attempts, exponential backoff, jitter). A provider hiccup should cost a retry, not the customer's turn. Deliberately **not** on `escalate`: retrying a node that creates a ticket duplicates it. |
| `CachePolicy` | On `retrieve`, keyed on intent + rewritten query, 300 s TTL. Retrieval is pure, so a repeated question costs one embed + search rather than every time. |
| `SqliteSaver` | Per-session checkpointing, which is what makes suspend/resume work across requests. |
| `interrupt()` | The human handoff. Side effects live in the preceding node, because an interrupting node re-runs from the top on resume. |
| Per-session locks | `SqliteSaver` already guards its own writes, so one global lock bought nothing and queued every customer behind whoever was waiting on the provider. Locking per conversation preserves the invariant that matters and measured 4.1x concurrent throughput. |
| LangSmith tracing | Opt-in via `TRACING_ENABLED` + `LANGSMITH_API_KEY`. Off by default because enabling it exports full prompts and customer messages to a third party. |

## Reranking: measured, then declined

A cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) is implemented in
[`app/rag/rerank.py`](../app/rag/rerank.py) and **off by default**, because the
measurement did not justify the cost:

```
python scripts/evaluate.py --compare-rerank

  metric                     hybrid    +rerank   delta
  recall@k                   1.0000     1.0000   +0.0000
  MRR                        0.9853     1.0000   +0.0147
  grounding accuracy         0.9744     0.9744   +0.0000
  cases whose expected-chunk rank changed: 1
```

One case out of 45 moved from rank 2 to rank 1, for **3.3x retrieval latency**
(11.4 ms → 37.8 ms) and a 90 MB model download. Recall@4 is already 100%, so the
chunk it promotes was already in the prompt the model read. It would earn its place
on a corpus where recall is the bottleneck; on this one it does not.

The more interesting finding came first. The initial version *blended* the
cross-encoder score into the fused score, which improved MRR **and quietly broke
grounding**:

```
"how do I get my money back"   0.544 -> 0.282   (below threshold: would be refused)
"someone accessed my account"  0.575 -> 0.291   (below threshold: would be refused)
```

`ms-marco` is calibrated for MS MARCO passage ranking, so on this corpus its logits
are meaningful only *relative to each other*: queries phrased close to an FAQ title
score near 1.0 and equally correct paraphrases score near 0. Fine for ordering,
useless as a confidence — and the refusal threshold depends on a calibrated
confidence. The evaluation set missed this because its phrasings sit close to the FAQ
titles; the **test suite caught it**, because it paraphrases deliberately.

Ranking and calibration are different jobs. The reranker now reorders only, and the
hybrid score it must not touch is left alone.

## Provider abstraction

`LLM_PROVIDER` is `openai` or `offline`. The default model is `gpt-5-mini`, and
`LLM_BASE_URL` points the same code path at any other OpenAI-compatible endpoint —
a self-hosted vLLM, Ollama, a gateway — without a code change.

### Reasoning models change what determinism means

The default model is a reasoning model with reasoning **on**
(`LLM_REASONING_EFFORT=low`), and that has two consequences the code handles
explicitly, because both fail silently otherwise.

**Temperature stops applying.** A gpt-5 model accepts `temperature` only when
reasoning is off, and `langchain-openai` *drops* any other value instead of raising.
So `temperature` is not sent at all when reasoning is enabled — sending it would be a
lie in the code about what the provider honours — and `health` reports
`temperature: null`, `temperature_applies: false`.

Repeatability therefore rests on the answer contract in the prompt and on the
post-generation verification pass, which re-checks every citation and value against
the retrieved sources. That was always the real guarantee; temperature was a
convenience on top of it.

**Reasoning tokens share the answer's budget.** They are billed as output tokens and
count against `max_completion_tokens`, so a 700-token budget can be consumed entirely
by reasoning, returning empty content — which would silently degrade every answer to
the extractive fallback. `llm_reasoning_token_headroom` (2500) is added on top of the
answer budget whenever reasoning is on, and if it still happens `_llm_text` logs the
spent token count and names the setting to change.

`config.is_reasoning_model` decides when any of this applies, so a non-reasoning model
never receives an unknown parameter and keeps its `temperature=0`.

Embeddings are deliberately decoupled: local `sentence-transformers` by default, so
the retrieval layer does not change when the chat provider does — including when the
configured endpoint has no embeddings route at all.

**Offline mode.** With no key configured the assistant still runs: rule-based
intent classification, and extractive answers quoted verbatim from the knowledge
base with their citations. It degrades to being less fluent, never to being
ungrounded — with no model available, the only safe answer is the source text
itself. Every test runs in this mode, so the suite is deterministic and needs no
network.

## Request flow

```
POST /api/v1/chat
  → auth: resolve the caller (JWT) or treat as anonymous
  → get_or_create_session, ownership check
  → if the thread is suspended: park the message on the ticket, do not re-enter the graph
  → log the user turn
  → graph.invoke(thread_id=session_id, context=ChatContext)
  → log the assistant turn with its analysis, sources, latency and token usage
  → return the answer + message_id (for feedback) + sources + path
```

A suspended session short-circuits before the graph on purpose: re-invoking a
thread that is sitting inside `interrupt()` would re-fire the interrupt. While a
human owns the conversation, incoming messages are appended to the ticket instead.

## Where the side effects live

Ticket creation sits in `escalate`, and the `interrupt()` sits in the separate
`await_human` node. A node that interrupts is re-executed from the top when it
resumes, so a side effect inside it happens twice — the first version created two
tickets per handoff, and `test_escalation_creates_exactly_one_ticket_even_after_resume`
now pins that down.
