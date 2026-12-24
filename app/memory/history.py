"""Keep complete recent exchanges and compact earlier exchanges into a summary."""
from dataclasses import replace
import logging
import re

from app.memory.schemas import MemoryTurn
from app.memory.store import ConversationSnapshot

logger = logging.getLogger(__name__)
CITATION_MARKER = re.compile(r"\[S\d+\]")


def make_turn(question: str, standalone_question: str, answer: str,
              status: str, answer_chars: int) -> MemoryTurn:
    # Citation IDs are local to a retrieval run and cannot be reused next turn.
    assistant = CITATION_MARKER.sub("", answer).strip()[:answer_chars]
    return MemoryTurn(user=question, standalone_question=standalone_question,
                      assistant=assistant, status=status)


def split_history(turns: tuple[MemoryTurn, ...], max_turns: int,
                  max_chars: int) -> tuple[tuple[MemoryTurn, ...], tuple[MemoryTurn, ...]]:
    """Trim whole older exchanges, preserving order and the most recent context."""
    if max_turns < 1 or max_chars < 1:
        raise ValueError("History limits must be positive")
    keep = 0
    size = 0
    for turn in reversed(turns):
        if keep >= max_turns or size + turn.text_chars > max_chars:
            break
        keep += 1
        size += turn.text_chars
    boundary = len(turns) - keep
    return turns[:boundary], turns[boundary:]


def append_turn(snapshot: ConversationSnapshot, turn: MemoryTurn, summarizer,
                *, max_turns: int, max_chars: int,
                max_summary_chars: int) -> ConversationSnapshot:
    dropped, recent = split_history((*snapshot.turns, turn), max_turns, max_chars)
    summary = snapshot.summary
    degraded = snapshot.summary_degraded
    if dropped:
        try:
            proposed = summarizer.summarize(summary, dropped, max_summary_chars)
            if not isinstance(proposed, str) or not proposed.strip():
                raise ValueError("Empty or invalid summary")
            proposed = CITATION_MARKER.sub("", proposed).strip()
            if not proposed:
                raise ValueError("Summary contains no conversational content")
            if len(proposed) > max_summary_chars:
                degraded = True
            summary = proposed[:max_summary_chars]
        except Exception as exc:
            # A failed summary must not discard the new completed answer.
            # The old summary is preserved, old turns are trimmed, and memory
            # loss is explicitly visible to the caller.
            logger.warning("Conversation summarization failed (%s)", type(exc).__name__)
            degraded = True
    return replace(snapshot, turns=recent, summary=summary,
                   summary_degraded=degraded)
