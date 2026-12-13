from app.schemas import RetrievedChunk


def select_context(chunks: list[RetrievedChunk], max_chunks: int,
                   max_chars: int) -> list[RetrievedChunk]:
    selected = []
    seen_ids = set()
    seen_content = set()
    total_chars = 0
    for chunk in chunks:
        if len(selected) >= max_chunks:
            break
        normalized_text = " ".join(chunk.text.split())
        if not normalized_text:
            continue
        content_key = (chunk.source, chunk.page, normalized_text)
        if chunk.chunk_id in seen_ids or content_key in seen_content:
            continue
        if total_chars + len(chunk.text) > max_chars:
            continue
        selected.append(chunk)
        seen_ids.add(chunk.chunk_id)
        seen_content.add(content_key)
        total_chars += len(chunk.text)
    return selected
