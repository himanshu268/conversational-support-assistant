"""Sentiment and frustration detection.

Two layers, both cheap and deterministic:

1. VADER (nltk) for polarity - tuned for short, informal, punctuation-heavy text,
   which is exactly what support chat looks like.
2. A domain frustration layer on top, because polarity alone misreads support
   messages: "this is the third time I'm asking" is neutral to VADER but is the
   single strongest handoff signal we have.

Frustration is scored 0-3 and accumulated across the session; the graph escalates
once the running count crosses FRUSTRATION_ESCALATION_THRESHOLD.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ lexicons

PROFANITY = {
    "wtf", "damn", "hell", "crap", "bullshit", "shit", "fuck", "fucking", "bloody",
    "useless", "pathetic", "garbage", "trash", "scam", "fraudsters", "cheats",
}

STRONG_NEGATIVE = {
    "ridiculous", "unacceptable", "outrageous", "appalling", "disgusting", "furious",
    "livid", "angry", "annoyed", "annoying", "irritating", "irritated",
    "frustrated", "frustrating", "fed up", "sick of", "disappointed", "disappointing",
    "worst", "horrible", "terrible", "awful", "never again", "cancel my account",
    "reporting you", "consumer court", "legal action", "sue", "complaint",
    "joke of a", "waste of my time", "no help", "not helpful", "unhelpful",
}

REPEAT_CUES = (
    r"\b(third|3rd|fourth|4th|fifth|5th)\s+time\b",
    r"\bagain and again\b",
    r"\bstill (?:no|not|waiting|haven'?t)\b",
    r"\bhow many times\b",
    r"\bas i (?:already )?(?:said|told|mentioned)\b",
    r"\bi keep (?:asking|telling)\b",
    r"\bnobody (?:is )?(?:helping|responding|replying)\b",
    r"\bno (?:one|body) (?:has )?(?:replied|responded|helped)\b",
)

HANDOFF_CUES = (
    r"\b(?:human|real person|live person|actual person)\b",
    r"\b(?:agent|representative|rep|advisor|executive|manager|supervisor)\b",
    r"\btalk to (?:someone|somebody|a person)\b",
    r"\bspeak (?:to|with) (?:someone|somebody|a person|a human)\b",
    r"\bconnect me\b",
    r"\btransfer me\b",
    r"\bescalate\b",
    r"\bcall me\b",
    r"\byour (?:boss|manager|supervisor)\b",
)

URGENCY_CUES = (
    r"\burgent(?:ly)?\b", r"\basap\b", r"\bimmediately\b", r"\bright now\b",
    r"\bemergency\b",
)

POSITIVE_CUES = {
    "thanks", "thank you", "thankyou", "thx", "great", "awesome", "perfect",
    "appreciate", "helpful", "brilliant", "nice", "cheers", "lovely", "excellent",
}

REPEAT_RE = [re.compile(p, re.I) for p in REPEAT_CUES]
HANDOFF_RE = [re.compile(p, re.I) for p in HANDOFF_CUES]
URGENCY_RE = [re.compile(p, re.I) for p in URGENCY_CUES]


@dataclass(slots=True)
class SentimentResult:
    label: str                 # positive | neutral | negative | very_negative
    score: float               # VADER compound, -1..1
    frustration_level: int     # 0..3
    wants_human: bool
    is_urgent: bool
    signals: list[str] = field(default_factory=list)

    @property
    def is_negative(self) -> bool:
        return self.label in {"negative", "very_negative"}

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label, "score": round(self.score, 4),
            "frustration_level": self.frustration_level,
            "wants_human": self.wants_human, "is_urgent": self.is_urgent,
            "signals": self.signals,
        }


@lru_cache(maxsize=1)
def _vader():
    """VADER analyser, or None if the lexicon is unavailable (offline install)."""
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer

        return SentimentIntensityAnalyzer()
    except Exception:                                        # pragma: no cover
        try:
            import nltk

            nltk.download("vader_lexicon", quiet=True)
            from nltk.sentiment.vader import SentimentIntensityAnalyzer

            return SentimentIntensityAnalyzer()
        except Exception:
            logger.warning("VADER unavailable - using lexicon-only sentiment")
            return None


def _fallback_polarity(text: str, lowered: str) -> float:
    """Keyword polarity for when the VADER lexicon cannot be loaded."""
    neg = sum(1 for w in STRONG_NEGATIVE | PROFANITY if w in lowered)
    pos = sum(1 for w in POSITIVE_CUES if w in lowered)
    raw = (pos - neg) / max(pos + neg, 1)
    return max(-1.0, min(1.0, raw))


def _shouting(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 8 and sum(c.isupper() for c in letters) / len(letters) > 0.7


def analyze_sentiment(text: str) -> SentimentResult:
    text = (text or "").strip()
    if not text:
        return SentimentResult("neutral", 0.0, 0, False, False)

    lowered = text.lower()
    signals: list[str] = []

    analyzer = _vader()
    if analyzer is not None:
        score = float(analyzer.polarity_scores(text)["compound"])
    else:
        score = _fallback_polarity(text, lowered)
        signals.append("vader_unavailable")

    # ---- domain frustration signals (each one is independently actionable) ----
    frustration = 0
    if any(p in lowered for p in PROFANITY):
        frustration += 2
        signals.append("profanity")
    if hits := [w for w in STRONG_NEGATIVE if w in lowered]:
        frustration += 1
        signals.append(f"strong_negative:{hits[0]}")
    if any(r.search(text) for r in REPEAT_RE):
        frustration += 2
        signals.append("repeat_complaint")
    if _shouting(text):
        frustration += 1
        signals.append("shouting")
    if text.count("!") >= 3 or "?!" in text:
        frustration += 1
        signals.append("punctuation_intensity")
    if score <= -0.5:
        frustration += 1
        signals.append("negative_polarity")

    is_urgent = any(r.search(text) for r in URGENCY_RE)
    if is_urgent:
        signals.append("urgency")
    wants_human = any(r.search(text) for r in HANDOFF_RE)
    if wants_human:
        signals.append("explicit_human_request")

    frustration = min(3, frustration)

    # ---- label: polarity, but frustration cues can override a bland score ----
    if frustration >= 3 or score <= -0.6:
        label = "very_negative"
    elif frustration >= 1 or score <= -0.15:
        label = "negative"
    elif score >= 0.35 or any(w in lowered for w in POSITIVE_CUES):
        label = "positive"
    else:
        label = "neutral"

    return SentimentResult(
        label=label, score=score, frustration_level=frustration,
        wants_human=wants_human, is_urgent=is_urgent, signals=signals,
    )
