from app.schemas import RetrievedChunk
from app.retrieval.context_selector import select_context


def make_chunk(chunk_id, text, source="security.pdf"):
    return RetrievedChunk(chunk_id=chunk_id, text=text, source=source, page=1,
                          score=0.75, score_type="rrf")


def test_duplicate_removal():
    chunks = [make_chunk("1", "MFA required."), make_chunk("2", "MFA required."),
              make_chunk("3", "Approval required.")]
    assert len(select_context(chunks, 6, 6000)) == 2


def test_context_budget():
    chunks = [make_chunk("1", "A" * 800), make_chunk("2", "B" * 800)]
    assert len(select_context(chunks, 6, 1000)) == 1


def test_preserve_distinct_sources():
    chunks = [make_chunk("1", "Same text.", "a.pdf"), make_chunk("2", "Same text.", "b.pdf")]
    assert len(select_context(chunks, 6, 6000)) == 2


def test_top_k():
    chunks = [make_chunk("1", "First"), make_chunk("2", "Second")]
    assert [chunk.chunk_id for chunk in select_context(chunks, 1, 100)] == ["1"]
