"""Runtime grounding verification.

The prompt asks the model not to invent facts, and the router refuses to call it
without evidence. Neither of those *checks the answer*. This module does, after
generation and before the customer sees anything:

1. **Citation validity** - every `[n]` marker must map to a source that was
   actually supplied. A model citing `[7]` when four sources were provided is
   fabricating provenance, which is worse than not citing at all.
2. **Value grounding** - every policy-shaped value in the answer (money, day and
   hour counts, percentages, windows like "3-5", calendar dates) must appear in
   the retrieved chunks or in the customer's live order payload.

Deliberately deterministic. An LLM-as-judge here would be slower, cost a second
call per turn, and could itself hallucinate agreement; the failure mode that
actually matters in support - an invented fee, window or timeline - is a numeric
claim, and numeric claims can be checked exactly.

The same functions back `scripts/evaluate.py`, so the offline metric and the
runtime guarantee are computed by one implementation rather than two that can
drift apart.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

# ------------------------------------------------------------------ extraction

CITATION_RE = re.compile(r"\[(\d{1,2})\]")
ORDER_DATA_MARKER_RE = re.compile(r"\[order data\]", re.I)

# Identifiers are provenance, not claims: FAQ-011 must not read as "11".
IDENTIFIER_RE = re.compile(
    r"\b(?:FAQ|POL|RET|SS|CUST|AWB|BD|DL|EE|IP|AR)[-\s]?[\w-]*\d[\w-]*", re.I
)
# The extractive fallback appends its own provenance footer.
CITATION_FOOTER_RE = re.compile(r"\n\s*Sources?\s*[:\-].*", re.S | re.I)
# A date is one fact, compared whole. No trailing \b: the answer renders
# "2026-08-19" while the source holds "2026-08-19T06:31:35+00:00".
DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}")

NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")

# Small integers, list markers and years are not policy claims. Ranges like "3-5"
# are checked as ranges, so their endpoints do not need to clear this bar alone.
IGNORED_NUMBERS = {"0", "1", "2", "3", "4", "5", "2024", "2025", "2026", "2027", "2028"}

# "3-5 business days", "1-2 hours": the pair is the claim.
RANGE_RE = re.compile(r"\b(\d{1,4})\s*[-–]\s*(\d{1,4})\b")


def numbers_in(text: str) -> set[str]:
    """Every number in the text, comma-normalised."""
    return {n.replace(",", "") for n in NUMBER_RE.findall(text or "")}


def ranges_in(text: str) -> set[str]:
    """Ranges, with dates removed first so "2026-09-01" is not read as "2026-09"."""
    return {f"{a}-{b}" for a, b in RANGE_RE.findall(DATE_RE.sub(" ", text or ""))}


def dates_in(text: str) -> set[str]:
    return set(DATE_RE.findall(text or ""))


def strip_provenance(text: str) -> str:
    """Remove citation markers, source ids and the footer before reading claims."""
    cleaned = CITATION_FOOTER_RE.sub("", text or "")
    cleaned = CITATION_RE.sub(" ", cleaned)
    cleaned = ORDER_DATA_MARKER_RE.sub(" ", cleaned)
    cleaned = IDENTIFIER_RE.sub(" ", cleaned)
    return cleaned


def claim_numbers(text: str) -> set[str]:
    """Numbers a reader would take as a policy claim."""
    cleaned = strip_provenance(text)
    cleaned = DATE_RE.sub(" ", cleaned)
    # Endpoints of a range are covered by the range check, so drop the ranges first.
    cleaned = RANGE_RE.sub(" ", cleaned)
    return {n for n in numbers_in(cleaned) if n not in IGNORED_NUMBERS}


def claim_ranges(text: str) -> set[str]:
    return ranges_in(strip_provenance(text))


def _range_endpoints(text: str) -> set[str]:
    """Endpoints of every range, so they are not double-counted as bare numbers."""
    out: set[str] = set()
    for a, b in RANGE_RE.findall(DATE_RE.sub(" ", text or "")):
        out.update({a, b})
    return out


def claim_dates(text: str) -> set[str]:
    return dates_in(strip_provenance(text))


def citations_in(text: str) -> set[int]:
    return {int(n) for n in CITATION_RE.findall(text or "")}


# ------------------------------------------------------------------ evidence

def build_evidence(
    source_texts: Iterable[str], order_payload: Optional[Any] = None
) -> str:
    """Everything the answer is allowed to draw a value from."""
    parts = [t for t in source_texts if t]
    if order_payload:
        parts.append(repr(order_payload))
    return "\n".join(parts)


@dataclass(slots=True)
class VerificationResult:
    ok: bool
    invalid_citations: list[int] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    unsupported_ranges: list[str] = field(default_factory=list)
    unsupported_dates: list[str] = field(default_factory=list)
    cited_sources: list[int] = field(default_factory=list)
    has_citations: bool = False

    @property
    def problems(self) -> list[str]:
        out: list[str] = []
        if self.invalid_citations:
            out.append(
                "cites sources that were not provided: "
                + ", ".join(f"[{c}]" for c in self.invalid_citations)
            )
        if self.unsupported_numbers:
            out.append("states numbers absent from the sources: "
                       + ", ".join(self.unsupported_numbers))
        if self.unsupported_ranges:
            out.append("states ranges absent from the sources: "
                       + ", ".join(self.unsupported_ranges))
        if self.unsupported_dates:
            out.append("states dates absent from the sources: "
                       + ", ".join(self.unsupported_dates))
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "has_citations": self.has_citations,
            "cited_sources": self.cited_sources,
            "invalid_citations": self.invalid_citations,
            "unsupported_numbers": self.unsupported_numbers,
            "unsupported_ranges": self.unsupported_ranges,
            "unsupported_dates": self.unsupported_dates,
            "problems": self.problems,
        }


def verify_answer(
    answer: str, *, evidence: str, source_count: int
) -> VerificationResult:
    """Check an answer against the evidence it was given. Never raises."""
    if not (answer or "").strip():
        return VerificationResult(ok=False)

    cited = citations_in(answer)
    invalid = sorted(c for c in cited if c < 1 or c > source_count)

    evidence_numbers = numbers_in(evidence) | _range_endpoints(evidence)
    evidence_ranges = ranges_in(evidence)
    evidence_dates = dates_in(evidence)

    unsupported_numbers = sorted(claim_numbers(answer) - evidence_numbers)
    # A range is supported either verbatim or by both endpoints appearing.
    unsupported_ranges = sorted(
        r for r in claim_ranges(answer)
        if r not in evidence_ranges
        and not set(r.split("-")).issubset(evidence_numbers)
    )
    unsupported_dates = sorted(claim_dates(answer) - evidence_dates)

    return VerificationResult(
        ok=not (invalid or unsupported_numbers or unsupported_ranges or unsupported_dates),
        invalid_citations=invalid,
        unsupported_numbers=unsupported_numbers,
        unsupported_ranges=unsupported_ranges,
        unsupported_dates=unsupported_dates,
        cited_sources=sorted(c for c in cited if 1 <= c <= source_count),
        # The extractive answer cites with a "Sources:" footer rather than inline
        # markers; both are provenance, so both count.
        has_citations=bool(cited)
        or bool(ORDER_DATA_MARKER_RE.search(answer or ""))
        or bool(CITATION_FOOTER_RE.search(answer or "")),
    )
