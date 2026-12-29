from types import SimpleNamespace
from langchain_core.messages import AIMessage
from app.agent.graph import build_agent_graph
from app.agent.schemas import EvidenceGrade, QueryRewrite
from app.schemas import RetrievedChunk, AuthorizedSearch, SearchFilters, ChatResponse
from app.services.answers import insufficient_answer


def chunk(name, text):
    return RetrievedChunk(chunk_id=name, source=f"{name}.md", text=text, score=.8)


class FakeRetriever:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.calls = []

    def retrieve(self, query, filters=None):
        self.calls.append((query, filters))
        return next(self.batches)


class FakeModel:
    def __init__(self, grades, rewrites=(), plan_query="contractor training"):
        self.grades = iter(grades)
        self.rewrites = iter(rewrites)
        self.plan_query = plan_query

    def bind_tools(self, tools):
        return SimpleNamespace(invoke=lambda _: AIMessage(content="", tool_calls=[{
            "name": tools[0].name, "args": {"query": self.plan_query}, "id": "plan"
        }]))

    def with_structured_output(self, schema):
        values = self.grades if schema is EvidenceGrade else self.rewrites
        return SimpleNamespace(invoke=lambda _: next(values))


class FakeGenerator:
    def __init__(self, answer=True):
        self.calls = []
        self.answer = answer

    def generate(self, question, chunks):
        self.calls.append((question, chunks))
        if not self.answer:
            return insufficient_answer()
        return ChatResponse(status="answered", answer="Supported answer", citations=[])


def initial(filters=None):
    return dict(question="What training is required for contractors?",
                filters=filters, messages=[], search_query="", attempted_queries=[],
                attempts=0, candidates=[], evidence=[], sufficient=False,
                missing_information="", stop_reason="", response=None)


def grade(ids, sufficient):
    return EvidenceGrade(relevant_ids=ids, sufficient_evidence=sufficient,
                         missing_information="" if sufficient else "Contractor-specific requirements")


def test_sufficient_first_search():
    retriever = FakeRetriever([[chunk("a", "Contractor training policy")]])
    generator = FakeGenerator()
    graph = build_agent_graph(retriever, FakeModel([grade(["S1"], True)]), generator)
    result = graph.invoke(initial())
    assert result["attempts"] == 1
    assert result["stop_reason"] == "answered"
    assert len(generator.calls) == 1


def test_corrective_retrieval_combines_evidence_and_preserves_filters():
    filters = AuthorizedSearch(groups=("employee",), filters=SearchFilters(file_type="md"))
    retriever = FakeRetriever([[chunk("a", "General access requirements")],
                               [chunk("b", "Training required for contractors")]])
    generator = FakeGenerator()
    model = FakeModel([grade(["S1"], False), grade(["S1", "S2"], True)],
                      [QueryRewrite(query="external personnel training")])
    result = build_agent_graph(retriever, model, generator).invoke(initial(filters))
    assert result["attempts"] == 2
    assert result["stop_reason"] == "answered"
    assert [c.chunk_id for c in generator.calls[0][1]] == ["a", "b"]
    assert generator.calls[0][0] == initial()["question"]
    assert all(f == filters for _, f in retriever.calls)


def test_repeated_query_stops():
    retriever = FakeRetriever([[chunk("a", "Incomplete evidence")]])
    generator = FakeGenerator()
    model = FakeModel([grade(["S1"], False)],
                      [QueryRewrite(query=" CONTRACTOR  TRAINING ")])
    result = build_agent_graph(retriever, model, generator).invoke(initial())
    assert result["attempts"] == 1
    assert result["stop_reason"] == "repeated_query"
    assert result["response"].status == "insufficient_evidence"
    assert not generator.calls


def test_budget_exhaustion():
    retriever = FakeRetriever([[], []])
    generator = FakeGenerator()
    model = FakeModel([], [QueryRewrite(query="external access onboarding")])
    result = build_agent_graph(retriever, model, generator, max_attempts=2).invoke(initial())
    assert result["attempts"] == 2
    assert result["stop_reason"] == "budget_exhausted"
    assert not generator.calls


def test_unknown_grade_ids_fail_closed():
    retriever = FakeRetriever([[chunk("a", "Some evidence")]])
    generator = FakeGenerator()
    model = FakeModel([grade(["S99"], True)])
    result = build_agent_graph(retriever, model, generator).invoke(initial())
    assert result["stop_reason"] == "invalid_grade"
    assert not generator.calls


def test_generation_rejection():
    retriever = FakeRetriever([[chunk("a", "Some evidence")]])
    generator = FakeGenerator(answer=False)
    model = FakeModel([grade(["S1"], True)])
    result = build_agent_graph(retriever, model, generator).invoke(initial())
    assert result["stop_reason"] == "generation_rejected"
    assert result["response"].status == "insufficient_evidence"


def test_empty_rewrite_stops():
    retriever = FakeRetriever([[]])
    generator = FakeGenerator()
    model = FakeModel([], [QueryRewrite(query="")])
    result = build_agent_graph(retriever, model, generator).invoke(initial())
    assert result["stop_reason"] == "invalid_rewrite"
    assert result["attempts"] == 1
