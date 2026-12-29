"""Trusted identity and internal retrieval scope; never populated from chat JSON."""
import re
from pydantic import BaseModel, ConfigDict, field_validator

GROUP = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}$")


def normalize_groups(values, *, allow_empty=False):
    if not isinstance(values, (list, tuple)) or len(values) > 100:
        raise ValueError("Invalid groups")
    if any(not isinstance(g, str) or not GROUP.fullmatch(g) for g in values):
        raise ValueError("Invalid groups")
    result = tuple(sorted(set(values)))
    if not allow_empty and not result:
        raise ValueError("No authorized groups")
    return result


class Principal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    subject: str
    groups: tuple[str, ...]

    @field_validator("subject")
    @classmethod
    def valid_subject(cls, value):
        if not value.strip() or len(value) > 256:
            raise ValueError("Invalid subject")
        return value

    @field_validator("groups", mode="before")
    @classmethod
    def valid_groups(cls, value):
        return normalize_groups(value)
