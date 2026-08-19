"""Knowledge-base editing over HTTP: add, change, retire and delete FAQs.

Writes require a login. The knowledge base is what every answer is grounded in, so an
anonymous caller being able to rewrite it would make the grounding guarantee
meaningless — you could simply insert the claim you wanted the bot to make.

Every write re-embeds and then *proves the change took*: the response runs the entry's
own question back through retrieval and reports whether it comes back. A create that
returns 201 but is not searchable is a silent failure, and this is a project where the
same class of bug (a reindex that reported success and changed nothing) has already
happened once.
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.auth import current_user
from app.db import User, get_db
from app.schemas import (
    DocumentUploadResponse,
    FAQCreateRequest,
    FAQOut,
    FAQUpdateRequest,
    FAQWriteResponse,
    KBDocumentOut,
    KBFileEntry,
    KBOverview,
    SupersedeRequest,
    SupersedeResponse,
)
from app.config import get_settings
from app.services import kb_admin

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter(prefix="/kb", tags=["knowledge base"])


def _retrieval_check(question: str) -> dict:
    """Run the entry's own question back through retrieval, as an honesty check."""
    from app.rag.retriever import get_retriever

    retriever = get_retriever()
    results = retriever.retrieve(question, top_k=3)
    return {
        "query": question,
        "grounded": retriever.is_grounded(results),
        "top_score": round(retriever.top_score(results), 4),
        "top_chunks": [r.chunk_id for r in results],
    }


def _others_answering(question: str, own_chunk_id: str) -> dict:
    """What else answers this question, besides the chunk just written or retired?

    Retiring removes a chunk, not a fact. The same figure often appears in a policy
    section as well as a FAQ, so the question can keep being answered from the other
    one - which looks like the retirement failed when it did exactly what it says.
    Reporting it turns a confusing outcome into an informative one.
    """
    from app.rag.retriever import get_retriever

    retriever = get_retriever()
    top = retriever.retrieve(question, top_k=8)
    others = [r for r in retriever.retrieve(question, top_k=4)
              if r.chunk_id != own_chunk_id and r.score >= settings.relevance_threshold]
    return {
        "question": question,
        "retired_chunk_excluded": own_chunk_id not in [r.chunk_id for r in top],
        "still_answered": bool(others),
        "by": [{"chunk_id": r.chunk_id, "citation": r.citation, "score": r.score,
                "last_updated": r.last_updated}
               for r in others],
    }


def _write_response(
    entry=None, *, deleted_chunk_id: Optional[str] = None,
    check_question: Optional[str] = None,
    retired_chunk_id: Optional[str] = None,
) -> FAQWriteResponse:
    result = kb_admin.reindex()
    survivors = None
    if retired_chunk_id and check_question:
        survivors = _others_answering(check_question, retired_chunk_id)
    elif entry is not None and check_question:
        # Editing one chunk does not change another that states the same policy. An
        # operator who edits a FAQ and sees the old figure still quoted has usually hit
        # exactly this, so name the other sources rather than letting them find out in
        # a demo.
        survivors = _others_answering(check_question, entry.chunk_id)

    # Retrieval finds chunks that answer the same *question*. It does not find a chunk
    # that states the same *fact* in another context: the membership terms promise Plus
    # members a 45-day return window, and neither the FAQ's question nor its new answer
    # retrieves that at any usable rank. A lexical figure scan does find it.
    competing = None
    if entry is not None:
        hits = kb_admin.competing_figures(entry.question, entry.answer, entry.chunk_id)
        competing = hits or None

    return FAQWriteResponse(
        entry=FAQOut.model_validate(entry) if entry is not None else None,
        deleted_chunk_id=deleted_chunk_id,
        reindexed_ms=result["reindexed_ms"],
        indexed_chunks=result["index"]["chunks"],
        retrieval_check=(_retrieval_check(check_question)
                         if check_question and not retired_chunk_id else None),
        still_answered_by=survivors,
        competing_figures=competing,
    )


# ------------------------------------------------------------------ reads

@router.get("/overview", response_model=KBOverview)
def overview(db: Session = Depends(get_db)) -> KBOverview:
    """Counts for the admin screen: authored baseline vs runtime edits vs indexed."""
    return KBOverview.model_validate(kb_admin.overview(db))


@router.get("/faqs", response_model=list[FAQOut])
def list_faqs(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    category: Optional[str] = None,
    db: Session = Depends(get_db),
) -> list[FAQOut]:
    """Runtime-authored and overridden entries. Reading is open; writing is not."""
    rows = kb_admin.list_entries(db, status=status_filter, category=category)
    return [FAQOut.model_validate(r) for r in rows]


@router.get("/faqs/files", response_model=list[KBFileEntry])
def list_file_entries(db: Session = Depends(get_db)) -> list[KBFileEntry]:
    """The authored corpus, flagged with which entries a DB row has changed."""
    rows = {r.chunk_id: r for r in kb_admin.list_entries(db)}
    out = []
    for c in kb_admin.file_chunks():
        row = rows.get(c["chunk_id"])
        # The stored chunk text is "Q: ...\nCategory: ...\nA: <answer>" for a FAQ and
        # plain prose for a policy section. Show the answer, not the framing.
        text = c["text"]
        answer = text.split("\nA: ", 1)[1] if "\nA: " in text else text
        out.append(KBFileEntry(
            chunk_id=c["chunk_id"], question=c["question"], answer=answer,
            category=c["category"], doc_type=c["doc_type"], citation=c["citation"],
            tags=list(c["tags"]),
            overridden=bool(row and row.status == "active"),
            disabled=bool(row and row.status == "disabled"),
        ))
    return out


# ------------------------------------------------------------------ documents

@router.get("/documents", response_model=list[KBDocumentOut])
def list_documents(db: Session = Depends(get_db)) -> list[KBDocumentOut]:
    return [KBDocumentOut.model_validate(d) for d in kb_admin.list_documents(db)]


@router.post("/documents", response_model=DocumentUploadResponse,
             status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    category: str = Query(..., description="knowledge-base category for this document"),
    title: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
) -> DocumentUploadResponse:
    """Upload a policy or help document; it is chunked, embedded and searchable.

    Accepts .txt, .md, .html, .csv, .json and text-based .pdf. Each chunk becomes a
    knowledge-base entry, so an uploaded document is retrieved and cited exactly like a
    hand-written FAQ - there is no separate "document" retrieval path to keep in sync.
    """
    raw = await file.read()
    try:
        doc = kb_admin.add_document(
            db, filename=file.filename or "upload", raw=raw, category=category,
            title=title, content_type=file.content_type, author_id=user.id,
        )
    except kb_admin.KBEntryNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "not found")
    except ValueError as exc:
        # Covers unsupported type, empty/scanned PDF, oversize, unknown category.
        raise HTTPException(422, str(exc))

    result = kb_admin.reindex()
    entries = kb_admin.list_entries(db)
    chunks = [
        {"chunk_id": e.chunk_id, "heading": e.question, "chars": len(e.answer),
         "preview": e.answer[:160]}
        for e in entries if e.document_id == doc.id
    ]
    return DocumentUploadResponse(
        document=KBDocumentOut.model_validate(doc),
        chunks=chunks,
        reindexed_ms=result["reindexed_ms"],
        indexed_chunks=result["index"]["chunks"],
        retrieval_check=_retrieval_check(doc.title),
    )


@router.delete("/documents/{document_id}", response_model=FAQWriteResponse)
def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
) -> FAQWriteResponse:
    """Remove a document and every chunk it contributed to the index."""
    try:
        filename, count = kb_admin.delete_document(db, document_id)
    except kb_admin.KBEntryNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No document {document_id}")
    logger.info("removed %s and its %d chunks", filename, count)
    return _write_response(deleted_chunk_id=filename)


@router.get("/faqs/{entry_id}", response_model=FAQOut)
def get_faq(entry_id: str, db: Session = Depends(get_db)) -> FAQOut:
    try:
        return FAQOut.model_validate(kb_admin.get_entry(db, entry_id))
    except kb_admin.KBEntryNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No knowledge-base entry {entry_id}")


# ------------------------------------------------------------------ writes

@router.post("/faqs", response_model=FAQWriteResponse, status_code=status.HTTP_201_CREATED)
def create_faq(
    payload: FAQCreateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
) -> FAQWriteResponse:
    """Add a FAQ, or override an authored one by passing its `chunk_id`."""
    try:
        entry = kb_admin.create_entry(
            db, question=payload.question, answer=payload.answer,
            category=payload.category, tags=payload.tags, chunk_id=payload.chunk_id,
            note=payload.note, author_id=user.id,
        )
    except kb_admin.DuplicateChunkId as exc:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"An entry for chunk_id {exc} already exists")
    except ValueError as exc:
        # 422 rather than the named constant: Starlette deprecated
        # HTTP_422_UNPROCESSABLE_ENTITY in favour of ..._CONTENT, and hardcoding the
        # number keeps this working across both.
        raise HTTPException(422, str(exc))
    return _write_response(entry, check_question=entry.question)


@router.put("/faqs/{entry_id}", response_model=FAQWriteResponse)
def update_faq(
    entry_id: str,
    payload: FAQUpdateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
) -> FAQWriteResponse:
    try:
        entry = kb_admin.update_entry(
            db, entry_id, question=payload.question, answer=payload.answer,
            category=payload.category, tags=payload.tags, status=payload.status,
            note=payload.note,
        )
    except kb_admin.KBEntryNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No knowledge-base entry {entry_id}")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if entry.status == "disabled":
        return _write_response(entry, check_question=entry.question,
                               retired_chunk_id=entry.chunk_id)
    return _write_response(entry, check_question=entry.question)


@router.post("/faqs/files/{chunk_id}/disable", response_model=FAQWriteResponse)
def disable_file_entry(
    chunk_id: str,
    note: Optional[str] = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
) -> FAQWriteResponse:
    """Retire an authored chunk without editing the file it came from."""
    try:
        entry = kb_admin.disable_file_entry(db, chunk_id, note=note, author_id=user.id)
    except kb_admin.KBEntryNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            f"No authored chunk {chunk_id}")
    return _write_response(entry, check_question=entry.question,
                           retired_chunk_id=chunk_id)


@router.post("/faqs/supersede", response_model=SupersedeResponse)
def supersede_chunks(
    body: SupersedeRequest,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
) -> SupersedeResponse:
    """Retire the chunks an edited entry replaces, so only the new figure is retrievable.

    Editing one entry cannot change what another document says. This is the operation
    that finishes the job, and it reports back whether the stale text is genuinely
    unreachable afterwards rather than asking anyone to take that on trust.
    """
    try:
        result = kb_admin.supersede(
            db, keep=body.keep, retire=body.retire, author_id=user.id,
        )
    except kb_admin.KBEntryNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No chunk {body.keep}")

    from app.rag.retriever import get_retriever

    retriever = get_retriever()
    k = settings.retrieval_top_k
    probes = [p for p in ([body.verify_question] + result["questions_retired"]) if p]

    # Retiring a chunk can remove coverage the kept entry does not replace: FAQ-009 says
    # "5 days", but for "how long do I have to return an item?" it ranks below the top-k
    # that generation actually sees, so retiring the policy section turned a wrong answer
    # into no answer. Every question the retired chunks used to answer is re-run through
    # the real top-k, and any that no longer reach the kept entry are reported as holes.
    holes, checked = [], []
    for probe in probes:
        top = retriever.retrieve(probe, top_k=k)
        ids = [r.chunk_id for r in top]
        hit = next((r for r in top if r.chunk_id == body.keep), None)
        row = {
            "question": probe,
            "keep_in_top_k": hit is not None,
            "keep_score": round(hit.score, 3) if hit else None,
            "answered_by": ids[:3],
            "stale_still_reachable": [c for c in result["retired"] if c in ids],
        }
        checked.append(row)
        if hit is None and not any(
            r.score >= settings.relevance_threshold for r in top
        ):
            holes.append(probe)

    return SupersedeResponse(
        keep=result["keep"],
        retired=result["retired"],
        not_found=result["not_found"],
        indexed_chunks=((result["index"] or {}).get("index") or {}).get("chunks"),
        reindexed_ms=(result["index"] or {}).get("reindexed_ms"),
        still_reachable=sorted({
            c for row in checked for c in row["stale_still_reachable"]
        }),
        probes=checked,
        coverage_gaps=holes,
    )


@router.delete("/faqs/{entry_id}", response_model=FAQWriteResponse)
def delete_faq(
    entry_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
) -> FAQWriteResponse:
    """Delete a row. Deleting an override restores the original authored entry."""
    try:
        chunk_id = kb_admin.delete_entry(db, entry_id)
    except kb_admin.KBEntryNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No knowledge-base entry {entry_id}")
    return _write_response(deleted_chunk_id=chunk_id)
