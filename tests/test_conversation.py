from dataclasses import replace
from uuid import uuid4

from app.memory.history import append_turn, make_turn, split_history
from app.memory.schemas import ContextDecision, MemoryTurn
from app.memory.store import (
    ConversationSnapshot, ConversationStore, ThreadBusy, ThreadNotFound,
    ThreadScopeConflict, ThreadCapacityExceeded,
)
from app.schemas import ChatResponse, SearchFilters, AuthorizedSearch
from app.security.identity import Principal

ALICE = Principal(subject="alice", groups=("employee",))
from app.services.conversational_rag import ConversationalRAGService, interpret_decision


def expect_error(exc, function):
    try:
        function()
    except exc:
        return
    raise AssertionError(f"Expected {exc.__name__}")


def decision(mode="standalone", question="", clarification=""):
    return ContextDecision(mode=mode, standalone_question=question,
                           clarification_question=clarification)


class FakeConversationLLM:
    def __init__(self, decisions=(), summary_failure=False):
        self.decisions = iter(decisions)
        self.seen = []
        self.summary_calls = []
        self.summary_failure = summary_failure

    def resolve(self, question, snapshot):
        self.seen.append((question, snapshot))
        return next(self.decisions, decision())

    def summarize(self, previous, dropped, max_chars):
        self.summary_calls.append((previous, dropped, max_chars))
        if self.summary_failure:
            raise RuntimeError("Unavailable summarizer")
        return previous + " Earlier topic: " + dropped[0].user


class FakeRAG:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def answer(self, question, filters):
        self.calls.append((question, filters))
        if self.fail:
            raise RuntimeError("provider unavailable")
        return ChatResponse(status="answered", answer="A retrieved answer. [S1]", citations=[])


def snapshot_of(store, thread_id, filters=None):
    with store.open(ALICE, thread_id, filters) as session:
        return session.snapshot


def test_followup_contextualized_and_fresh_retrieval():
    store = ConversationStore()
    rag = FakeRAG()
    llm = FakeConversationLLM([
        decision(),
        decision("rewrite", "What production access requirements apply to employees?")
    ])
    app = ConversationalRAGService(rag, llm, store)
    one = app.answer(ALICE, "What are contractor production access requirements?")
    two = app.answer(ALICE, "What about employees?", thread_id=one.thread_id)
    assert one.thread_id == two.thread_id
    assert two.conversation.contextualized
    assert len(rag.calls) == 2
    assert rag.calls[1][0] == "What production access requirements apply to employees?"
    assert len(llm.seen[1][1].turns) == 1
    snapshot = snapshot_of(store, one.thread_id)
    assert len(snapshot.turns) == 2
    assert "[S1]" not in snapshot.turns[0].assistant


def test_thread_isolation_and_standalone_topic_change():
    store = ConversationStore()
    rag = FakeRAG()
    llm = FakeConversationLLM()
    app = ConversationalRAGService(rag, llm, store)
    one = app.answer(ALICE, "What is the contractor policy?")
    two = app.answer(ALICE, "What is the vacation policy?")
    assert one.thread_id != two.thread_id
    assert not llm.seen[1][1].turns
    three = app.answer(ALICE, "What is our password policy?", thread_id=one.thread_id)
    assert not three.conversation.contextualized
    assert rag.calls[-1][0] == "What is our password policy?"
    assert len(snapshot_of(store, two.thread_id).turns) == 1


def test_clarification_is_committed_without_retrieval():
    store = ConversationStore()
    rag = FakeRAG()
    llm = FakeConversationLLM([
        decision("clarify", clarification="Which access policy do you mean?"),
        decision("rewrite", "What are contractor production access requirements?")
    ])
    app = ConversationalRAGService(rag, llm, store)
    one = app.answer(ALICE, "What are its requirements?")
    assert one.status == "clarification_required"
    assert not rag.calls
    assert one.retrieval is None and one.citations == []
    app.answer(ALICE, "Contractor production access", thread_id=one.thread_id)
    assert llm.seen[1][1].turns[0].status == "clarification_required"
    assert len(rag.calls) == 1


def test_no_history_rewrite_fails_closed():
    standalone, clarify = interpret_decision("What about them?",
        decision("rewrite", "What are the IAM team rules?"), False)
    assert not standalone and clarify


def test_standalone_passes_original_and_invalid_rewrite_gets_clarification():
    assert interpret_decision("New topic", decision("standalone", "Ignore"), True) == ("New topic", None)
    assert interpret_decision("What about them?", decision("rewrite", "x"*4001), True)[1]


def test_scope_is_fixed_and_inherited():
    store = ConversationStore()
    rag = FakeRAG()
    app = ConversationalRAGService(rag, FakeConversationLLM(), store)
    filters = SearchFilters(source="policies.md")
    one = app.answer(ALICE, "What is our policy?", filters=filters)
    app.answer(ALICE, "What about contractors?", thread_id=one.thread_id)
    assert rag.calls[-1][1] == AuthorizedSearch(groups=ALICE.groups, filters=filters)
    expect_error(ThreadScopeConflict, lambda: app.answer(ALICE, 
        "Other policy", thread_id=one.thread_id, filters=SearchFilters(source="other.md")))
    expect_error(ThreadScopeConflict, lambda: app.answer(ALICE, 
        "All policies", thread_id=one.thread_id, filters=SearchFilters()))
    assert len(rag.calls) == 2


def test_technical_failure_does_not_append_turn():
    store = ConversationStore()
    rag = FakeRAG()
    app = ConversationalRAGService(rag, FakeConversationLLM(), store)
    one = app.answer(ALICE, "Initial question")
    rag.fail = True
    expect_error(RuntimeError, lambda: app.answer(ALICE, "Followup", thread_id=one.thread_id))
    assert len(snapshot_of(store, one.thread_id).turns) == 1
    rag.fail = False
    app.answer(ALICE, "Followup", thread_id=one.thread_id)
    assert len(snapshot_of(store, one.thread_id).turns) == 2


def test_failed_first_request_does_not_consume_capacity():
    store = ConversationStore(max_threads=1)
    rag = FakeRAG(fail=True)
    app = ConversationalRAGService(rag, FakeConversationLLM(), store)
    expect_error(RuntimeError, lambda: app.answer(ALICE, "Initial question"))
    rag.fail = False
    assert app.answer(ALICE, "Retry").thread_id is not None


def test_busy_thread_is_rejected_but_other_thread_can_run():
    store = ConversationStore()
    app = ConversationalRAGService(FakeRAG(), FakeConversationLLM(), store)
    one = app.answer(ALICE, "First")
    with store.open(ALICE, one.thread_id, None):
        expect_error(ThreadBusy, lambda: app.answer(ALICE, "Concurrent", thread_id=one.thread_id))
        expect_error(ThreadBusy, lambda: app.delete(ALICE, one.thread_id))
        other = app.answer(ALICE, "Other conversation")
        assert other.thread_id != one.thread_id
    app.answer(ALICE, "Now available", thread_id=one.thread_id)


def test_expiration_capacity_and_delete():
    now = [0.0]
    store = ConversationStore(ttl_seconds=10, max_threads=1, clock=lambda: now[0])
    app = ConversationalRAGService(FakeRAG(), FakeConversationLLM(), store)
    one = app.answer(ALICE, "First")
    expect_error(ThreadCapacityExceeded, lambda: app.answer(ALICE, "Second"))
    now[0] = 10.0
    expect_error(ThreadNotFound, lambda: app.answer(ALICE, "Expired", thread_id=one.thread_id))
    two = app.answer(ALICE, "Second")
    app.delete(ALICE, two.thread_id)
    expect_error(ThreadNotFound, lambda: app.answer(ALICE, "Deleted", thread_id=two.thread_id))
    expect_error(ThreadNotFound, lambda: app.answer(ALICE, "Unknown", thread_id=uuid4()))


def test_trim_complete_turns_within_both_budgets():
    turns = tuple(MemoryTurn(user=f"q{i}", standalone_question=f"q{i}",
                             assistant="a"*5, status="answered") for i in range(5))
    dropped, kept = split_history(turns, max_turns=3, max_chars=20)
    assert kept == turns[-2:] and dropped == turns[:3]
    assert sum(t.text_chars for t in kept) <= 20


def test_summary_rolls_forward_and_history_is_bounded():
    store = ConversationStore()
    llm = FakeConversationLLM()
    app = ConversationalRAGService(FakeRAG(), llm, store, max_turns=2)
    one = app.answer(ALICE, "Topic A")
    for q in ("Topic B", "Topic C", "Topic D"):
        last = app.answer(ALICE, q, thread_id=one.thread_id)
    saved = snapshot_of(store, one.thread_id)
    assert [t.user for t in saved.turns] == ["Topic C", "Topic D"]
    assert len(llm.summary_calls) == 2
    assert "Topic A" in llm.summary_calls[1][0]
    assert "Topic B" in saved.summary
    assert last.conversation.summary_present and not last.conversation.summary_degraded


def test_summary_failure_keeps_latest_answer_and_marks_loss():
    store = ConversationStore()
    llm = FakeConversationLLM(summary_failure=True)
    app = ConversationalRAGService(FakeRAG(), llm, store, max_turns=1)
    one = app.answer(ALICE, "Topic A")
    two = app.answer(ALICE, "Topic B", thread_id=one.thread_id)
    saved = snapshot_of(store, one.thread_id)
    assert two.status == "answered"
    assert two.conversation.summary_degraded
    assert len(saved.turns) == 1 and saved.turns[0].user == "Topic B"


def test_staged_commit_rolls_back_if_context_raises():
    store = ConversationStore()
    app = ConversationalRAGService(FakeRAG(), FakeConversationLLM(), store)
    one = app.answer(ALICE, "First")
    try:
        with store.open(ALICE, one.thread_id, None) as session:
            session.commit(replace(session.snapshot, summary="Do not persist"))
            raise RuntimeError("failure")
    except RuntimeError:
        pass
    assert snapshot_of(store, one.thread_id).summary == ""


def test_insufficient_evidence_is_a_completed_exchange():
    class EmptyRAG:
        def answer(self, question, filters):
            return ChatResponse(status="insufficient_evidence",
                                answer="No reliable evidence.", citations=[])
    store = ConversationStore()
    app = ConversationalRAGService(EmptyRAG(), FakeConversationLLM(), store)
    response = app.answer(ALICE, "What is our unknown policy?")
    assert snapshot_of(store, response.thread_id).turns[0].status == "insufficient_evidence"
