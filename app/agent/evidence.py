from app.agent.complex_state import SearchResult
from app.retrieval.context_selector import select_context
from app.schemas import RetrievedChunk


def merge_results(results: list[SearchResult], max_chunks: int,
                  max_chars: int) -> list[RetrievedChunk]:
    """Round-robin ranks across jobs, never compare unrelated score scales."""
    groups = [result.chunks for result in sorted(results, key=lambda r: r.job.job_id)]
    ranked = [
        group[rank]
        for rank in range(max((len(g) for g in groups), default=0))
        for group in groups
        if rank < len(group)
    ]
    return select_context(ranked, max_chunks, max_chars)


def evidence_context(chunks: list[RetrievedChunk]) -> list[dict]:
    return [
        {"id": f"S{i}", "source": c.source, "page": c.page, "content": c.text}
        for i, c in enumerate(chunks, 1)
    ]
