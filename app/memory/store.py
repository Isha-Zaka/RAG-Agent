"""Bounded process-local storage for development, not a distributed checkpointer."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from time import monotonic
from typing import Callable, Iterator
from uuid import UUID, uuid4

from app.memory.schemas import MemoryTurn
from app.schemas import SearchFilters
from app.security.identity import Principal


class ThreadNotFound(Exception):
    pass


class ThreadBusy(Exception):
    pass


class ThreadScopeConflict(Exception):
    pass


class ThreadCapacityExceeded(Exception):
    pass


@dataclass(frozen=True)
class ConversationSnapshot:
    thread_id: UUID
    filters: SearchFilters | None
    principal: Principal
    turns: tuple[MemoryTurn, ...] = ()
    summary: str = ""
    summary_degraded: bool = False


@dataclass
class _Entry:
    snapshot: ConversationSnapshot
    last_used: float
    busy: bool = False


@dataclass
class Session:
    snapshot: ConversationSnapshot
    updated: ConversationSnapshot | None = None

    def commit(self, updated: ConversationSnapshot) -> None:
        """Stage a completed turn; publish only on normal context-manager exit."""
        if (updated.thread_id != self.snapshot.thread_id
                or updated.filters != self.snapshot.filters
                or updated.principal != self.snapshot.principal):
            raise ValueError("Conversation identity and filter scope cannot change")
        self.updated = updated


def copy_scope(filters: SearchFilters | None) -> SearchFilters | None:
    if filters is None or (not filters.source and not filters.file_type):
        return None
    return filters.model_copy(deep=True)


def copy_snapshot(snapshot: ConversationSnapshot) -> ConversationSnapshot:
    return replace(snapshot, filters=copy_scope(snapshot.filters))


class ConversationStore:
    def __init__(self, *, ttl_seconds: int = 1800, max_threads: int = 100,
                 clock: Callable[[], float] = monotonic):
        if ttl_seconds < 1 or max_threads < 1:
            raise ValueError("Store limits must be positive")
        self.ttl_seconds = ttl_seconds
        self.max_threads = max_threads
        self._clock = clock
        self._lock = Lock()
        self._entries: dict[UUID, _Entry] = {}

    def _prune_expired(self, now: float) -> None:
        expired = [
            thread_id for thread_id, entry in self._entries.items()
            if not entry.busy and now - entry.last_used >= self.ttl_seconds
        ]
        for thread_id in expired:
            del self._entries[thread_id]

    @contextmanager
    def open(self, principal: Principal, thread_id: UUID | None,
             filters: SearchFilters | None) -> Iterator[Session]:
        """Reserve one thread for the whole turn, without holding the global lock."""
        if not isinstance(principal, Principal):
            raise ValueError("Authenticated principal required")
        with self._lock:
            now = self._clock()
            self._prune_expired(now)
            created = thread_id is None
            if created:
                if len(self._entries) >= self.max_threads:
                    raise ThreadCapacityExceeded()
                thread_id = uuid4()
                entry = _Entry(ConversationSnapshot(thread_id, copy_scope(filters), principal), now)
                self._entries[thread_id] = entry
            else:
                entry = self._entries.get(thread_id)
                if entry is None or entry.snapshot.principal != principal:
                    raise ThreadNotFound()
                if entry.busy:
                    raise ThreadBusy()
                # Omitted filters inherit the existing scope. Explicit changes
                # require a fresh thread (including an explicit empty filter).
                if filters is not None and copy_scope(filters) != entry.snapshot.filters:
                    raise ThreadScopeConflict()
            entry.busy = True
            session = Session(copy_snapshot(entry.snapshot))

        normal_exit = False
        try:
            yield session
            normal_exit = True
        finally:
            with self._lock:
                committed = normal_exit and session.updated is not None
                if committed:
                    entry.snapshot = copy_snapshot(session.updated)
                    entry.last_used = self._clock()
                elif created:
                    # Failed first requests do not leave an orphan conversation.
                    del self._entries[thread_id]
                entry.busy = False

    def delete(self, principal: Principal, thread_id: UUID) -> None:
        with self._lock:
            self._prune_expired(self._clock())
            entry = self._entries.get(thread_id)
            if entry is None or entry.snapshot.principal.subject != principal.subject:
                raise ThreadNotFound()
            if entry.busy:
                raise ThreadBusy()
            del self._entries[thread_id]
