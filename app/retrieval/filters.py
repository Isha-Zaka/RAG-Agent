from qdrant_client import models
from app.schemas import SearchFilters


def build_search_filter(filters: SearchFilters | None) -> models.Filter | None:
    if filters is None:
        return None
    conditions = []
    if filters.source:
        conditions.append(models.FieldCondition(
            key="source", match=models.MatchValue(value=filters.source)
        ))
    if filters.file_type:
        conditions.append(models.FieldCondition(
            key="file_type", match=models.MatchValue(value=filters.file_type)
        ))
    return models.Filter(must=conditions) if conditions else None
