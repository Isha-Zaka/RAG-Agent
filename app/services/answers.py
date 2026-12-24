from app.schemas import GroundedAnswer, RetrievedChunk, Citation, ChatResponse


def insufficient_answer() -> ChatResponse:
    return ChatResponse(
        status="insufficient_evidence",
        answer="I could not find sufficient information in the available enterprise documents to answer your question reliably.",
        citations=[],
    )


def build_response(generated: GroundedAnswer,
                   evidence: dict[str, RetrievedChunk]) -> ChatResponse:
    if not generated.sufficient_evidence or not generated.claims:
        return insufficient_answer()
    answer_parts = []
    citations = {}
    for claim in generated.claims:
        if not claim.text.strip() or not claim.citation_ids:
            return insufficient_answer()
        if any(citation_id not in evidence for citation_id in claim.citation_ids):
            return insufficient_answer()
        ids = list(dict.fromkeys(claim.citation_ids))
        references = " ".join(f"[{citation_id}]" for citation_id in ids)
        answer_parts.append(f"{claim.text.strip()} {references}")
        for citation_id in ids:
            chunk = evidence[citation_id]
            citations[citation_id] = Citation(
                citation_id=citation_id, source=chunk.source, page=chunk.page,
                chunk_id=chunk.chunk_id, excerpt=chunk.text,
                document_id=chunk.document_id, content_version=chunk.content_version,
                source_modified_at=chunk.source_modified_at,
            )
    return ChatResponse(status="answered", answer="\n\n".join(answer_parts),
                        citations=list(citations.values()))
