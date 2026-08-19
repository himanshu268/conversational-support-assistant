"""Document upload: parse, clean, chunk, and hand back retrieval-ready pieces.

Separate from `scripts/clean_data.py` because it is a different job. That script
normalises a *known* corpus — a helpdesk CSV export and four policy documents whose
structure we control. This handles an arbitrary file someone drops into the admin UI,
where the only safe assumption is "prose, possibly with markup".

Chunking is by structure first and size second: split on headings and blank lines, then
pack the pieces into windows of roughly `TARGET_CHARS` with a small overlap. Fixed-width
splitting is what produces chunks that end mid-sentence and retrieve badly; respecting
paragraph boundaries costs nothing and keeps each chunk independently readable, which is
what the grounding prompt needs since the model may only see one of them.
"""
from __future__ import annotations

import html
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

logger = logging.getLogger(__name__)

# Roughly matches the authored corpus (avg 309 chars), so an uploaded document competes
# on equal terms in retrieval rather than winning or losing on length alone.
TARGET_CHARS = 700
MAX_CHARS = 1100
MIN_CHARS = 120
OVERLAP_CHARS = 90

SUPPORTED = {".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".pdf", ".json"}

TAG_RE = re.compile(r"<[^>]+>")
SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b.*?</\1>", re.S | re.I)
HEADING_RE = re.compile(r"^(?:#{1,6}\s+\S|\d{1,2}[.)]\s+\S|[A-Z][A-Z0-9 ,&/'-]{6,}$)")
WS_RE = re.compile(r"[ \t ]+")

UNICODE_FIXES = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": " - ", "‑": "-", "−": "-",
    "…": "...", " ": " ", "​": "", "﻿": "",
    "×": "x", "•": "-", "₹": "INR ",
}


class UnsupportedDocument(ValueError):
    pass


class EmptyDocument(ValueError):
    pass


@dataclass(slots=True)
class DocumentChunk:
    index: int
    heading: str
    text: str


# ------------------------------------------------------------------ extraction

def _strip_markup(text: str) -> str:
    text = SCRIPT_STYLE_RE.sub(" ", text)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</(p|li|h[1-6]|tr|div|section)>", "\n", text, flags=re.I)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.I)
    text = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " -> ", text, flags=re.I)
    text = TAG_RE.sub("", text)
    # html.unescape twice: exports frequently double-encode (&amp;#45;).
    return html.unescape(html.unescape(text))


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for bad, good in UNICODE_FIXES.items():
        text = text.replace(bad, good)
    # Markdown heading markers are deliberately KEPT here: chunking uses them to
    # split on structure, and _blocks strips them afterwards. Removing them at this
    # stage flattened every document into one unstructured blob.
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = WS_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(filename: str, raw: bytes) -> str:
    """Plain text from a supported upload. Raises rather than guessing."""
    suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if suffix not in SUPPORTED:
        raise UnsupportedDocument(
            f"{suffix or filename!r} is not supported. Upload one of: "
            + ", ".join(sorted(SUPPORTED))
        )

    if suffix == ".pdf":
        from pypdf import PdfReader
        from io import BytesIO

        reader = PdfReader(BytesIO(raw))
        pages = [(page.extract_text() or "") for page in reader.pages]
        text = "\n\n".join(pages)
        if not text.strip():
            raise EmptyDocument(
                "No text could be extracted. Scanned PDFs need OCR, which this "
                "does not do — upload a text-based PDF or paste the content instead."
            )
        return _normalise(text)

    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw.decode("latin-1", errors="replace")

    if suffix in {".html", ".htm"}:
        decoded = _strip_markup(decoded)
    elif suffix == ".json":
        import json

        try:
            decoded = json.dumps(json.loads(decoded), indent=1, ensure_ascii=False)
        except Exception:
            pass                                    # treat it as plain text
    return _normalise(decoded)


# ------------------------------------------------------------------ chunking

def _blocks(text: str) -> Iterable[tuple[str, str]]:
    """(heading, paragraph) pairs, carrying the last heading seen."""
    heading = ""
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        first = block.splitlines()[0].strip()
        if HEADING_RE.match(first) and len(first) <= 90:
            heading = first.lstrip("# ").strip()
            body = "\n".join(block.splitlines()[1:]).strip()
            if body:
                yield heading, body
            continue
        yield heading, block


def chunk_text(text: str, *, target: int = TARGET_CHARS) -> list[DocumentChunk]:
    """Pack paragraphs into ~target-sized chunks without breaking sentences."""
    chunks: list[DocumentChunk] = []
    buffer, buffer_heading = "", ""

    def flush() -> None:
        nonlocal buffer, buffer_heading
        body = buffer.strip()
        if len(body) >= MIN_CHARS or (body and not chunks):
            chunks.append(DocumentChunk(len(chunks), buffer_heading, body))
        elif body and chunks:
            # Too small to stand alone: append to the previous chunk rather than
            # emitting a fragment that can never retrieve on its own.
            chunks[-1].text = f"{chunks[-1].text}\n{body}"[:MAX_CHARS + 400]
        buffer, buffer_heading = "", ""

    for heading, block in _blocks(text):
        if not buffer:
            buffer_heading = heading
        # A single oversized paragraph is split on sentence ends, with a little
        # overlap so a fact spanning the seam survives in one piece somewhere.
        if len(block) > MAX_CHARS:
            flush()
            sentences = re.split(r"(?<=[.!?])\s+", block)
            current = ""
            for sentence in sentences:
                if current and len(current) + len(sentence) + 1 > target:
                    chunks.append(DocumentChunk(len(chunks), heading, current.strip()))
                    current = current[-OVERLAP_CHARS:] + " " + sentence
                else:
                    current = f"{current} {sentence}".strip()
            if current.strip():
                chunks.append(DocumentChunk(len(chunks), heading, current.strip()))
            continue

        candidate = f"{buffer}\n\n{block}".strip() if buffer else block
        if len(candidate) > target and buffer:
            flush()
            buffer, buffer_heading = block, heading
        else:
            buffer = candidate

    flush()
    for i, chunk in enumerate(chunks):
        chunk.index = i
    return [c for c in chunks if c.text.strip()]


def parse_document(filename: str, raw: bytes) -> list[DocumentChunk]:
    text = extract_text(filename, raw)
    if not text.strip():
        raise EmptyDocument(f"{filename} contained no readable text.")
    chunks = chunk_text(text)
    if not chunks:
        raise EmptyDocument(f"{filename} produced no usable chunks.")
    logger.info("parsed %s into %d chunks (%d chars)", filename, len(chunks), len(text))
    return chunks
