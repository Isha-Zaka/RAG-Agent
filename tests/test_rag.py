from app.schemas import RetrievedChunk, GroundedAnswer, Claim
from app.services.answers import build_response


def sample_evidence():
    return {"S1": RetrievedChunk(chunk_id="chunk-1", text="Production access requires MFA.",
                                 source="access-control.pdf", page=5, score=0.87)}


def test_valid_citation():
    result = build_response(GroundedAnswer(sufficient_evidence=True, claims=[
        Claim(text="Production access requires MFA.", citation_ids=["S1"])
    ]), sample_evidence())
    assert result.status == "answered"
    assert "[S1]" in result.answer
    assert result.citations[0].page == 5


def test_fabricated_citation():
    result = build_response(GroundedAnswer(sufficient_evidence=True, claims=[
        Claim(text="Access is unrestricted.", citation_ids=["S99"])
    ]), sample_evidence())
    assert result.status == "insufficient_evidence"
    assert result.citations == []


def test_insufficient_evidence():
    result = build_response(GroundedAnswer(sufficient_evidence=False, claims=[]), sample_evidence())
    assert result.status == "insufficient_evidence"


def test_claim_without_citations():
    result = build_response(GroundedAnswer(sufficient_evidence=True, claims=[
        Claim(text="Unsupported statement.", citation_ids=[])
    ]), sample_evidence())
    assert result.status == "insufficient_evidence"
