# Prompt design

The requirement is "deterministic, grounded responses (not hallucinated)". A
prompt alone cannot deliver that, because a prompt is a request and a model can
decline it. So grounding is enforced in three independent places, and only one of
them is the prompt.

## 1. Control flow — the model is never asked to answer without evidence

`route_after_retrieve` decides between `generate`, `clarify`, `refuse` and
`escalate` **before** any generation call. If the fused retrieval score is below
`RELEVANCE_THRESHOLD` the generation node is not reached. This is the layer that
actually prevents hallucination: the strongest prompt in the world still fails
sometimes, but a code path that is never taken fails never.

## 2. Context shape — citing is cheaper than inventing

Retrieved chunks arrive as numbered, id-tagged blocks:

```
[1] source_id=FAQ-011 | FAQ FAQ-011 - How long does a refund take? | relevance=0.62
Q: How long does a refund take?
Category: Returns, Refunds & Cancellation
A: Refund is initiated after quality check at our warehouse (1-2 business days...)
```

Numbering makes `[1]` a one-token citation, and it makes a *missing* citation
detectable. Each FAQ chunk embeds question + category + answer together, so
retrieval matches how customers phrase things while the model reads the answer.

The turn prompt puts evidence first and the question last:

```
## EARLIER CONVERSATION SUMMARY      (only once a thread has been compressed)
## CUSTOMER PROFILE                  (membership, city, active order ids)
## CUSTOMER DATA — live lookup       (cite as [order data])
## KNOWLEDGE BASE                    (the ONLY policy source; cite as [1], [2])
## TONE NOTE                         (only when sentiment is negative)
## CUSTOMER MESSAGE
```

Two details that matter:

- **Live order data outranks the KB for that specific order.** Rule 4 of the
  system prompt says so explicitly, and the profile/order blocks are labelled
  "verified account data — safe to use". Otherwise a model reading a generic
  "3-5 business days" policy will contradict an order that is actually delayed.
- **The tone note is conditional.** Injecting "the customer may be frustrated" on
  every turn teaches the model to apologise to people who are perfectly calm. It
  appears only when the sentiment layer reports negative, and it carries the
  concrete signals that fired (`repeat_complaint`, `profanity`) rather than a
  vague mood label.

## 3. The system prompt — rules, and what to do when they bind

Full text: [`app/agent/prompts.py`](../app/agent/prompts.py).

The grounding section is written as five rules, ordered so the awkward cases are
covered rather than implied:

1. Every factual claim comes from the knowledge base or the customer data block.
2. Cite inline as `[1]`, `[2]`; customer-specific facts as `[order data]`.
3. If the KB does not cover it, say
   *"I don't have that in my support knowledge base"* and offer a human. Never
   guess, never generalise from a similar policy, never invent numbers, dates,
   links or ticket IDs.
4. If the KB and the order data disagree, prefer the order data for that order and
   say which was used.
5. Never state a fee, window or timeline that is absent from the context, **even
   if it sounds obviously right.**

Rule 5 is the one that earns its place. Rules 1–3 stop a model that knows it is
guessing; rule 5 targets the more common failure, where a plausible number
("returns are usually 30 days") arrives with complete confidence because it *is*
usually true.

### Determinism

- `temperature = 0.0` everywhere that matters.
- The answer contract fixes length (40–120 words, max 5 bullets), forbids preamble
  and emoji, and allows a trailing question **only** when something is genuinely
  still needed from the customer. Without that last clause every answer ends in
  "Is there anything else I can help with?".
- Escalation text is templated, not generated: a ticket id, queue position and SLA
  must be identical every time, and there is nothing for a model to add.

### Refusals and clarifications get their own prompts

`REFUSAL_PROMPT` is told what the reason is (outside our support, or not in the
KB), instructed not to attempt a partial answer, and required to name three things
it *can* do. A refusal that just says no is a worse product than one that
redirects.

`CLARIFY_PROMPT` receives the specific missing item — "their order ID (format
SS-2026-XXXXX)" — rather than being asked to work out what is missing.

## Intent classification

`INTENT_SYSTEM_PROMPT` uses structured output (a Pydantic schema) to return
intent, confidence, out-of-scope, needs-order-lookup, order id, and a
**rewritten standalone query**. That rewrite is what makes multi-turn retrieval
work: "and how long do I have to return it?" is unsearchable on its own, and gets
resolved against the history before it reaches the retriever.

Cost control and safety both live in the same place:

- The classifier is only called when the rule-based pass is not already confident
  (`confidence < 0.9`), so greetings and obvious matches skip the round trip.
- Rules **override** the model afterwards for the two cases where a creative
  classification is unacceptable: an explicit request for a human, and a suspected
  account compromise. Both are detected by regex and force the intent regardless
  of what the model returned.

## Sentiment prompting: none

Sentiment is VADER plus a domain lexicon, not an LLM call. It is per-turn,
latency-sensitive, and needs to be identical run to run. It also catches what
polarity models miss — *"as I already told you, this is the third time I'm
asking"* is neutral to VADER and is the strongest handoff signal in the whole
system.

## Measuring it

`scripts/evaluate.py` checks the number that matters: for every grounded answer,
does it state a figure that appears in **neither** its retrieved sources nor the
customer's order data? Source ids, citation footers and rendered dates are
excluded (they are not policy claims), and dates are compared whole against the
live order payload.

Current result on the 45-case set: **0% hallucination rate, 100% of grounded
answers carry sources, 100% routing accuracy.**
