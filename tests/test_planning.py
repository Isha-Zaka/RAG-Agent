from app.agent.planning import (
    PlannedSearch, RetrievalPlan, HopResolution, SearchJob,
    validate_plan, valid_hop, reserve_jobs,
)
from app.agent.complex_state import SearchResult
from app.agent.evidence import merge_results
from app.schemas import RetrievedChunk, AuthorizedSearch, SearchFilters
from app.agent.complex_tools import make_retrieval_tools


def step(query, goal="Find evidence", tool="hybrid"):
    return PlannedSearch(goal=goal, query=query, tool=tool)


def test_invalid_plan_falls_back():
    plan = RetrievalPlan(strategy="parallel", steps=[step("one")])
    result = validate_plan(plan, "Original question", 3)
    assert result.strategy == "simple"
    assert result.steps[0].query == "Original question"


def test_parallel_plan_over_budget_falls_back():
    plan = RetrievalPlan(strategy="parallel", steps=[step("one"), step("two"), step("three")])
    assert validate_plan(plan, "Original question", 2).strategy == "simple"


def test_duplicate_plan_queries_rejected():
    plan = RetrievalPlan(strategy="parallel", steps=[step("one"), step(" ONE ")])
    assert validate_plan(plan, "question", 3).strategy == "simple"


def test_sequential_plan_discards_guessed_query():
    plan = RetrievalPlan(strategy="sequential", steps=[step("find owner"), step("guessed escalation")])
    result = validate_plan(plan, "Find owner and escalation", 3)
    assert result.strategy == "sequential"
    assert result.steps[1].query == ""


def test_budget_reserved_atomically():
    jobs = reserve_jobs([step("one"), step("two")], 1, [("hybrid", "old")], 3)
    assert [job.job_id for job in jobs] == [2, 3]
    try:
        reserve_jobs([step("one"), step("two")], 2, [], 3)
    except ValueError:
        pass
    else:
        raise AssertionError("Over-budget batch was not rejected")


def test_repeated_query_rejected_but_alternate_tool_allowed():
    attempted = [("hybrid", "access")]
    try:
        reserve_jobs([step(" ACCESS ")], 1, attempted, 6)
    except ValueError:
        pass
    else:
        raise AssertionError("Repeated query was not rejected")
    assert reserve_jobs([step("access", tool="keyword")], 1, attempted, 6)[0].tool == "keyword"


def test_hop_requires_evidence_and_anchor():
    resolution = HopResolution(query="IAM team escalation", tool="hybrid",
                               anchor="IAM team", support_ids=["S1"])
    assert valid_hop(resolution, {"S1": "Owned by the IAM team."})
    assert not valid_hop(resolution, {"S1": "Owned by the HR team."})
    assert not valid_hop(resolution, {"S2": "Owned by the IAM team."})
    assert not valid_hop(resolution.model_copy(update={"query": "Escalation"}), {"S1": "Owned by the IAM team."})


def test_round_robin_merge_is_deterministic_and_deduplicated():
    def chunk(id):
        return RetrievedChunk(chunk_id=id, text=f"document {id}", source=f"{id}.md", score=0.7)
    a, b, c, d = map(chunk, ["a", "b", "c", "d"])
    job1 = SearchJob(job_id=1, goal="compare employees", query="employees", tool="hybrid")
    job2 = SearchJob(job_id=2, goal="compare contractors", query="contractors", tool="keyword")
    result1 = SearchResult(job=job1, chunks=[a, b, c])
    result2 = SearchResult(job=job2, chunks=[a, d])
    assert [c.chunk_id for c in merge_results([result2, result1], 4, 1000)] == ["a", "b", "d", "c"]
    assert [c.chunk_id for c in merge_results([result2, result1], 2, 1000)] == ["a", "b"]
    assert len(merge_results([result1, result2], 4, len(a.text))) == 1


def test_registry_preserves_filters_and_selects_tool():
    class FakeRetriever:
        def retrieve(self, query, filters):
            assert filters.filters.source == "public.md"
            return ["hybrid", query]

        def retrieve_keyword(self, query, filters):
            assert filters.filters.source == "public.md"
            return ["keyword", query]

    execute = make_retrieval_tools(FakeRetriever())
    filters = AuthorizedSearch(groups=("employee",), filters=SearchFilters(source="public.md"))
    assert execute("hybrid", "meaning", filters) == ["hybrid", "meaning"]
    assert execute("keyword", "SEC-104", filters) == ["keyword", "SEC-104"]
    try:
        execute("unknown", "query", filters)
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown tool was not rejected")
