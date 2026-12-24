"""Conversation lifecycle around the existing per-request V4 retrieval graph."""
from uuid import UUID

from app.memory.history import make_turn, append_turn
from app.memory.schemas import ContextDecision
from app.memory.store import ConversationStore
from app.schemas import ChatResponse, ConversationDiagnostics, SearchFilters

DEFAULT_CLARIFICATION = "Could you clarify which policy, requirement or topic you mean?"


def interpret_decision(question: str, decision: ContextDecision,
                       has_history: bool) -> tuple[str, str | None]:
    """Return (standalone_question, clarification_or_none)."""
    if decision.mode == "standalone":
        return question, None
    if decision.mode == "rewrite":
        rewritten = decision.standalone_question.strip()
        if has_history and rewritten and len(rewritten) <= 4000:
            return rewritten, None
        return "", DEFAULT_CLARIFICATION
    clarification = decision.clarification_question.strip()
    return "", clarification if 0 < len(clarification) <= 500 else DEFAULT_CLARIFICATION


class ConversationalRAGService:
    def __init__(self, rag, conversation_llm, store: ConversationStore, *,
                 max_turns: int = 6, history_chars: int = 16000,
                 summary_chars: int = 3000, answer_chars: int = 3000):
        self.rag = rag
        self.conversation_llm = conversation_llm
        self.store = store
        self.max_turns = max_turns
        self.history_chars = history_chars
        self.summary_chars = summary_chars
        self.answer_chars = answer_chars

    def answer(self, question: str, filters: SearchFilters | None = None,
               thread_id: UUID | None = None) -> ChatResponse:
        with self.store.open(thread_id, filters) as session:
            snapshot = session.snapshot
            decision = self.conversation_llm.resolve(question, snapshot)
            standalone, clarification = interpret_decision(
                question, decision, bool(snapshot.turns or snapshot.summary)
            )

            if clarification is not None:
                response = ChatResponse(status="clarification_required",
                                        answer=clarification, citations=[])
            else:
                # Only the resolved question and fixed scope enter the V4 graph.
                # No conversation memory is passed as document evidence.
                response = self.rag.answer(question=standalone, filters=snapshot.filters)

            turn = make_turn(question, standalone, response.answer, response.status,
                             self.answer_chars)
            updated = append_turn(
                snapshot, turn, self.conversation_llm,
                max_turns=self.max_turns, max_chars=self.history_chars,
                max_summary_chars=self.summary_chars,
            )

            complete = response.model_copy(update={
                "thread_id": snapshot.thread_id,
                "conversation": ConversationDiagnostics(
                    contextualized=bool(standalone and standalone != question),
                    recent_turns=len(updated.turns),
                    summary_present=bool(updated.summary),
                    summary_degraded=updated.summary_degraded,
                ),
            })
            # Commit only after a complete logical answer and memory update.
            # An exception anywhere before exiting this context preserves history.
            session.commit(updated)
            return complete

    def delete(self, thread_id: UUID) -> None:
        self.store.delete(thread_id)
