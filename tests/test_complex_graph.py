import json
from threading import Lock
from types import SimpleNamespace
from app.agent.complex_graph import build_complex_graph
from app.agent.planning import RetrievalPlan, PlannedSearch, HopResolution, CorrectiveSearch
from app.agent.schemas import EvidenceGrade
from app.schemas import RetrievedChunk, AuthorizedSearch, SearchFilters, ChatResponse
from app.services.answers import insufficient_answer


def chunk(name, text):
    return RetrievedChunk(chunk_id=name, source=f"{name}.md", text=text, score=.8)


class FakeRetriever:
    def __init__(self, by_query):
        self.by_query = by_query
        self.calls = []
        self.lock = Lock()

    def _get(self, tool, query, filters):
        with self.lock:
            self.calls.append((tool, query, filters))
        return self.by_query[(tool, query)]

    def retrieve(self, query, filters=None):
        return self._get("hybrid", query, filters)

    def retrieve_keyword(self, query, filters=None):
        return self._get("keyword", query, filters)


class FakeModel:
    def __init__(self, plan, grades, hops=(), rewrites=()):
        self.responses = {
            RetrievalPlan: iter([plan]),
            EvidenceGrade: iter(grades),
            HopResolution: iter(hops),
            CorrectiveSearch: iter(rewrites),
        }
        self.inputs = []

    def with_structured_output(self, schema):
        def invoke(messages):
            self.inputs.append((schema, json.loads(messages[-1].content)))
            return next(self.responses[schema])
        return SimpleNamespace(invoke=invoke)


class FakeGenerator:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def generate(self, question, chunks):
        self.calls.append((question, chunks))
        return insufficient_answer() if self.fail else ChatResponse(
            status="answered", answer="Supported answer", citations=[])


def initial(filters=None, question="Compare employee and contractor access."):
    return dict(question=question, filters=filters, plan=None, next_step=0,
                pending=[], jobs=[], attempts=0, attempted=[], results=[],
                candidates=[], evidence=[], sufficient=False, missing_information="",
                blocked_hop=False, stop_reason="", response=None)


def plan(strategy, *queries):
    return RetrievalPlan(strategy=strategy, steps=[
        PlannedSearch(goal=goal, query=query, tool=tool)
        for goal, query, tool in queries
    ])


def grade(ids, sufficient=True):
    return EvidenceGrade(relevant_ids=ids, sufficient_evidence=sufficient,
                         missing_information="" if sufficient else "Missing requirement")


def run(retriever, model, generator, state=None, **kwargs):
    graph = build_complex_graph(retriever, model, generator, **kwargs)
    return graph.invoke(state or initial(),
                        config={"recursion_limit": 60, "max_concurrency": 3})


def test_simple_path():
    p = plan("simple", ("employee policy", "employee access", "hybrid"))
    retriever = FakeRetriever({("hybrid", "employee access"): [chunk("a", "MFA required")]})
    result = run(retriever, FakeModel(p, [grade(["S1"])]), FakeGenerator())
    assert result["attempts"] == 1 and result["stop_reason"] == "answered"


def test_parallel_joins_both_results_and_keeps_filters():
    p = plan("parallel", ("employees", "employees", "hybrid"),
             ("contractors", "SEC-104 contractors", "keyword"))
    filters = AuthorizedSearch(groups=("employee",), filters=SearchFilters(source="company.md"))
    retriever = FakeRetriever({
        ("hybrid", "employees"): [chunk("a", "Employees use MFA")],
        ("keyword", "SEC-104 contractors"): [chunk("b", "Contractors use MFA and training")],
    })
    # Both workers must receive the original filters. Result order is deterministic
    # after merge, not dependent on which worker finishes first.
    generator = FakeGenerator()
    result = run(retriever, FakeModel(p, [grade(["S1", "S2"])]), generator, initial(filters))
    assert result["attempts"] == 2 and result["stop_reason"] == "answered"
    assert sorted(c[0] for c in retriever.calls) == ["hybrid", "keyword"]
    assert all(c[2] == filters for c in retriever.calls)
    assert [c.chunk_id for c in generator.calls[0][1]] == ["a", "b"]


def test_dependency_resolved_from_previous_result():
    p = plan("sequential", ("Find access owner", "access owner", "hybrid"),
             ("Find owner's escalation", "", "hybrid"))
    retriever = FakeRetriever({
        ("hybrid", "access owner"): [chunk("a", "Owner is the IAM team.")],
        ("hybrid", "IAM team escalation"): [chunk("b", "Escalate to the IAM on-call lead.")],
    })
    hop = HopResolution(query="IAM team escalation", tool="hybrid", anchor="IAM team", support_ids=["S1"])
    model = FakeModel(p, [grade(["S1", "S2"])], hops=[hop])
    generator = FakeGenerator()
    result = run(retriever, model, generator,
                 initial(question="Who owns access and what is their escalation?"))
    assert result["attempts"] == 2 and result["stop_reason"] == "answered"
    assert [c[1] for c in retriever.calls] == ["access owner", "IAM team escalation"]
    context = next(data for schema, data in model.inputs if schema is HopResolution)
    assert "IAM team" in context["previous_evidence"][0]["content"]
    assert [c.chunk_id for c in generator.calls[0][1]] == ["a", "b"]


def test_unsupported_hop_blocks_search_then_can_fall_back():
    p = plan("sequential", ("Find owner", "access owner", "hybrid"), ("escalation", "", "hybrid"))
    retriever = FakeRetriever({("hybrid", "access owner"): [chunk("a", "Owner unknown.")]})
    hop = HopResolution(query="Imaginary team escalation", tool="hybrid",
                        anchor="Imaginary team", support_ids=["S1"])
    model = FakeModel(p, [grade([], False)], hops=[hop],
                      rewrites=[CorrectiveSearch(query="", tool="hybrid")])
    result = run(retriever, model, FakeGenerator())
    assert result["blocked_hop"] is True and result["attempts"] == 1
    assert result["response"].status == "insufficient_evidence"


def test_corrective_search_after_parallel():
    p = plan("parallel", ("employee access", "employees", "hybrid"),
             ("contractor access", "contractors", "hybrid"))
    retriever = FakeRetriever({
        ("hybrid", "employees"): [chunk("a", "Employee MFA")],
        ("hybrid", "contractors"): [],
        ("keyword", "SEC-104"): [chunk("b", "Contractor MFA")],
    })
    model = FakeModel(p, [grade(["S1"], False), grade(["S1", "S2"])],
                      rewrites=[CorrectiveSearch(query="SEC-104", tool="keyword")])
    result = run(retriever, model, FakeGenerator())
    assert result["attempts"] == 3 and result["stop_reason"] == "answered"


def test_total_budget_counts_each_worker():
    p = plan("parallel", ("employees", "employees", "hybrid"),
             ("contractors", "contractors", "hybrid"))
    retriever = FakeRetriever({("hybrid", "employees"): [], ("hybrid", "contractors"): []})
    result = run(retriever, FakeModel(p, []), FakeGenerator(), max_searches=2)
    assert result["attempts"] == 2 and result["stop_reason"] == "budget_exhausted"


def test_invalid_grade_rejected():
    p = plan("simple", ("employee policy", "employees", "hybrid"))
    retriever = FakeRetriever({("hybrid", "employees"): [chunk("a", "MFA")]})
    result = run(retriever, FakeModel(p, [grade(["S99"])]), FakeGenerator())
    assert result["stop_reason"] == "invalid_grade"


def test_repeated_corrective_search_stops():
    p = plan("simple", ("employee policy", "employees", "hybrid"))
    retriever = FakeRetriever({("hybrid", "employees"): []})
    result = run(retriever, FakeModel(p, [], rewrites=[
        CorrectiveSearch(query=" EMPLOYEES ", tool="hybrid")
    ]), FakeGenerator())
    assert result["stop_reason"] == "repeated_query" and result["attempts"] == 1
