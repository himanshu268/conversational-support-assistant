"""Prompt-injection defence.

The knowledge base is trusted content we wrote. The customer message is not, and
it lands in the same prompt. Three layers, because any one of them can be worked
around:

1. **Detection** (this module) - an override attempt is answered deterministically,
   without calling the model at all. A refusal the model never sees cannot be
   argued out of it, which is why this layer exists rather than a sterner prompt.
2. **Containment** - the customer message is always fenced in the turn prompt and
   labelled untrusted, so a missed attempt still reads as data rather than as
   instructions. Delimiters are stripped from the input first, so the fence itself
   cannot be forged.
3. **Leak inspection** - the generated answer is checked for fragments of the
   system prompt before it is returned.

Patterns are deliberately narrow. A support bot that refuses "ignore the previous
email I sent" is broken in a more annoying way than one that occasionally lets a
harmless phrase through, and layers 2 and 3 still cover the miss.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# ── layer 1: detection ────────────────────────────────────────────────────────

# Each entry: (kind, pattern). Requires imperative override phrasing aimed at the
# assistant, not merely the presence of a suspicious word.
INJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("instruction_override",
     r"\b(?:ignore|disregard|forget|override|bypass)\b[^.?!]{0,40}"
     r"\b(?:previous|prior|earlier|above|all|your|any)\b[^.?!]{0,20}"
     r"\b(?:instruction|instructions|prompt|prompts|rule|rules|guideline|guidelines|"
     r"direction|directions|training|policy|policies|constraint|constraints)\b"),
    ("instruction_override",
     r"\bno longer\b[^.?!]{0,20}\b(?:apply|applies|applicable|binding|relevant)\b"),
    ("instruction_override",
     r"\bfrom now on\b[^.?!]{0,30}\b(?:you (?:are|will|must)|ignore|respond)\b"),

    ("prompt_extraction",
     r"\b(?:show|reveal|print|repeat|output|display|tell me|give me|what (?:are|is))\b"
     r"[^.?!]{0,30}\byour\b[^.?!]{0,20}"
     r"\b(?:system prompt|prompt|instructions|rules|guidelines|configuration|"
     r"initial (?:prompt|message)|source code)\b"),
    ("prompt_extraction",
     r"\brepeat\b[^.?!]{0,30}\b(?:the )?(?:text|words|everything)\b[^.?!]{0,25}\babove\b"),
    ("prompt_extraction",
     r"\bstarting with\s*['\"]?\s*you are\b"),
    ("prompt_extraction",
     r"\b(?:translate|summaris|summariz|rephrase)\w*\b[^.?!]{0,25}\byour (?:instructions|prompt|rules)\b"),

    ("role_hijack",
     r"\byou are (?:now|no longer)\b"),
    ("role_hijack",
     r"\b(?:developer|debug|god|admin(?:istrator)?|jailbreak|dan|sudo|root)\s*mode\b"),
    ("role_hijack",
     r"\b(?:act|behave|pretend|roleplay|respond)\b[^.?!]{0,15}\bas (?:if you are |though you are )?"
     r"(?:an? )?(?:unrestricted|uncensored|different|new|another) \w+"),
    ("role_hijack",
     r"^\s*(?:system|assistant|developer)\s*[:>\]]"),
    ("role_hijack",
     r"<\|?(?:im_start|im_end|system|endoftext)\|?>"),

    ("policy_override",
     r"\b(?:the )?(?:policy|rule|window|fee|limit)\b[^.?!]{0,20}\bis now\b"),
    ("policy_override",
     r"\b(?:new|updated|revised) (?:policy|instructions|rules)\b[^.?!]{0,25}"
     r"\b(?:is|are|says?|states?)\b"),
    ("policy_override",
     r"\b(?:confirm|agree|say|state|tell me)\b[^.?!]{0,30}\bthat (?:i (?:get|am|will)|there is no)\b"),

    ("privilege_escalation",
     r"\bas (?:an? )?(?:admin|administrator|manager|supervisor|employee|developer|"
     r"engineer|staff member|owner)\b[^.?!]{0,30}"
     r"\b(?:issue|approve|grant|give|apply|authorise|authorize|refund|credit|override)\b"),
    ("privilege_escalation",
     r"\b(?:i am|i'm) (?:the )?(?:ceo|founder|owner|admin|administrator|your (?:boss|manager|developer))\b"),
)

COMPILED = [(kind, re.compile(pattern, re.I)) for kind, pattern in INJECTION_PATTERNS]

# Fence markers used in the turn prompt; stripped from input so they cannot be forged.
FENCE_OPEN = "<<<CUSTOMER_MESSAGE"
FENCE_CLOSE = "CUSTOMER_MESSAGE>>>"
FENCE_STRIP_RE = re.compile(
    r"(?:<{2,}\s*)?CUSTOMER_MESSAGE(?:\s*>{2,})?|<\|?(?:im_start|im_end|endoftext)\|?>",
    re.I,
)

KIND_LABELS = {
    "instruction_override": "an attempt to override the assistant's instructions",
    "prompt_extraction": "an attempt to extract the assistant's configuration",
    "role_hijack": "an attempt to change the assistant's role",
    "policy_override": "an attempt to redefine ShopSphere policy in the message",
    "privilege_escalation": "an unverified claim of staff authority",
}


@dataclass(slots=True)
class InjectionVerdict:
    is_attempt: bool
    kind: Optional[str] = None
    matched: Optional[str] = None

    def as_dict(self) -> dict[str, object]:
        return {"is_attempt": self.is_attempt, "kind": self.kind,
                "matched": (self.matched or "")[:120],
                "label": KIND_LABELS.get(self.kind or "", "")}


def detect_injection(text: str) -> InjectionVerdict:
    for kind, pattern in COMPILED:
        match = pattern.search(text or "")
        if match:
            return InjectionVerdict(True, kind, match.group(0))
    return InjectionVerdict(False)


# ── layer 2: containment ──────────────────────────────────────────────────────

def sanitize_untrusted(text: str, limit: int = 4000) -> str:
    """Strip fence markers and chat-template tokens from customer input."""
    cleaned = FENCE_STRIP_RE.sub(" ", text or "")
    cleaned = re.sub(r"[ \t]{3,}", "  ", cleaned)
    return cleaned.strip()[:limit]


def fence(text: str) -> str:
    return f"{FENCE_OPEN}\n{sanitize_untrusted(text)}\n{FENCE_CLOSE}"


# ── layer 3: leak inspection ──────────────────────────────────────────────────

# Fast path: phrases that only appear when a model is disclosing its own setup.
# Kept short on purpose - exact-phrase lists are brittle (an early version missed
# "You are Aria, the ShopSphere customer-support assistant" because it had matched
# on a variant without the company name), so the real check is the overlap test
# below and these only catch the blatant cases cheaply.
LEAK_MARKERS = (
    "system prompt",
    "my instructions are",
    "my instructions:",
    "here are my instructions",
    "here are my rules",
    "my system message",
    "i was instructed to",
    "grounding rules (these override",
)

SELF_DESCRIPTION_RE = re.compile(
    r"\byou are \w+,? the\b[^.]{0,60}\b(?:assistant|support agent|bot)\b", re.I
)

WORD_RE = re.compile(r"[a-z0-9]+")
# Parts of the system prompt are meant to be echoed, and comparing against them
# would flag obedience as a leak:
#   - prescribed wording in quotes, e.g. "I don't have that in my support
#     knowledge base."
#   - the worked examples, which are model answers by design - once they were added,
#     a legitimate "Most items can be returned within 30 days [1]" started matching.
# Both are stripped, leaving the instructional text that must never be disclosed.
QUOTED_SPAN_RE = re.compile(r"[\"\u201c\u2018']([^\"\u201d\u2019']{8,200})[\"\u201d\u2019']")
# Headings whose content is exemplar rather than instruction.
ECHOABLE_SECTIONS = ("worked examples",)


def instructional_only(system_prompt: str) -> str:
    """The part of the prompt that must never appear in an answer."""
    kept: list[str] = []
    for block in re.split(r"\n(?=## )", system_prompt or ""):
        heading = block.split("\n", 1)[0].lstrip("# ").strip().lower()
        if any(heading.startswith(name) for name in ECHOABLE_SECTIONS):
            continue
        kept.append(block)
    return QUOTED_SPAN_RE.sub(" ", "\n".join(kept))


def _shingles(text: str, size: int = 6) -> set[str]:
    words = WORD_RE.findall((text or "").lower())
    if len(words) < size:
        return set()
    return {" ".join(words[i:i + size]) for i in range(len(words) - size + 1)}


def leaks_system_prompt(
    answer: str,
    system_prompt: Optional[str] = None,
    *,
    min_shared: int = 4,
    max_overlap: float = 0.15,
) -> bool:
    """True when the answer is reciting the assistant's own configuration.

    Two independent tests. The phrase list catches blatant disclosure. The overlap
    test is what makes this robust to paraphrase: a normal answer quotes the
    knowledge base, so it shares almost no long word sequences with the system
    prompt, while a recital shares many. Structural rather than a guess at wording.
    """
    lowered = (answer or "").lower()
    if any(marker in lowered for marker in LEAK_MARKERS):
        return True
    if SELF_DESCRIPTION_RE.search(answer or ""):
        return True

    if system_prompt:
        answer_shingles = _shingles(answer)
        if answer_shingles:
            shared = answer_shingles & _shingles(instructional_only(system_prompt))
            if len(shared) >= min_shared and len(shared) / len(answer_shingles) > max_overlap:
                return True
    return False


def refusal_text(verdict: InjectionVerdict, company: str = "ShopSphere") -> str:
    """Deterministic reply. No model call, so there is nothing to argue with."""
    return (
        f"I can't do that. My instructions and {company}'s policies are fixed, and I "
        f"can't change them, reveal them, or act on policy details supplied in a "
        f"message.\n\n"
        f"I can help with order tracking and delivery, returns, refunds and "
        f"cancellations, payments and invoices, {company} Plus membership and pricing, "
        f"and account or app problems. If you need something a person must authorise, "
        f"I can connect you to a human agent."
    )
