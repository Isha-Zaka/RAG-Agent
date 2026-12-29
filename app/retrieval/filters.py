from qdrant_client import models
from app.schemas import AuthorizedSearch


def build_search_filter(scope: AuthorizedSearch) -> models.Filter:
    if not isinstance(scope, AuthorizedSearch):
        raise RuntimeError("Missing authorization scope")
    # Array intersection: at least one allowed document group must match.
    conditions = [models.FieldCondition(
        key="allowed_groups",
        match=models.MatchAny(any=list(scope.groups)),
    )]
    filters = scope.filters
    if filters and filters.source:
        conditions.append(models.FieldCondition(
            key="source", match=models.MatchValue(value=filters.source)
        ))
    if filters and filters.file_type:
        conditions.append(models.FieldCondition(
            key="file_type", match=models.MatchValue(value=filters.file_type)
        ))
    return models.Filter(must=conditions)
