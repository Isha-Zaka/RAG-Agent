import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, END, StateGraph
from langgraph.types import Send

from app.agent.complex_state import ComplexState, WorkerState, SearchResult
from app.agent.complex_tools import make_retrieval_tools
from app.agent.complex_prompts import (
    COMPLEX_PLAN_PROMPT, HOP_PROMPT, COMPLEX_GRADE_PROMPT, CORRECTIVE_PROMPT,
)
from app.agent.planning import (
    RetrievalPlan, HopResolution, CorrectiveSearch, PlannedSearch,
    validate_plan, valid_hop, reserve_jobs, search_key,
)
from app.agent.schemas import EvidenceGrade
from app.agent.evidence import merge_results, evidence_context
from app.services.answers import insufficient_answer


def build_complex_graph(retriever, model, generator, *,
                        max_searches: int = 6, max_plan_steps: int = 3,
                        max_chunks: int = 12, max_chars: int = 12000):
    if min(max_searches, max_plan_steps, max_chunks, max_chars) < 1:
        raise ValueError("Limits must be positive")
    max_plan_steps = min(max_plan_steps, max_searches)
    execute_tool = make_retrieval_tools(retriever)
    planner = model.with_structured_output(RetrievalPlan)
    resolver = model.with_structured_output(HopResolution)
    grader = model.with_structured_output(EvidenceGrade)
    rewriter = model.with_structured_output(CorrectiveSearch)

    def invoke(chain, prompt, data):
        return chain.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=json.dumps(data, ensure_ascii=False)),
        ])

    def plan(state: ComplexState) -> dict:
        proposed = invoke(planner, COMPLEX_PLAN_PROMPT, {
            "question": state["question"], "max_steps": max_plan_steps,
        })
        plan = validate_plan(proposed, state["question"], max_plan_steps)
        first = plan.steps[:1] if plan.strategy == "sequential" else plan.steps
        return {"plan": plan, "next_step": len(first), "pending": first}

    def dispatch(state: ComplexState) -> dict:
        jobs = reserve_jobs(state["pending"], state["attempts"],
                            state["attempted"], max_searches)
        return {
            "jobs": jobs,
            "attempts": state["attempts"] + len(jobs),
            "attempted": [*state["attempted"],
                          *(search_key(job.tool, job.query) for job in jobs)],
            "pending": [],
        }

    def fan_out(state: ComplexState) -> list[Send]:
        return [Send("retrieve_worker", {
            "job": job, "filters": state["filters"]
        }) for job in state["jobs"]]

    def retrieve_worker(state: WorkerState) -> dict:
        job = state["job"]
        chunks = execute_tool(job.tool, job.query, state["filters"])
        return {"results": [SearchResult(job=job, chunks=chunks)]}

    def merge(state: ComplexState) -> dict:
        return {"candidates": merge_results(state["results"], max_chunks, max_chars)}

    def after_merge(state: ComplexState) -> str:
        plan = state["plan"]
        if (plan.strategy == "sequential" and
                state["next_step"] < len(plan.steps) and
                not state["blocked_hop"] and
                state["attempts"] < max_searches):
            return "resolve_hop"
        return "grade"

    def resolve_hop(state: ComplexState) -> dict:
        plan = state["plan"]
        goal = plan.steps[state["next_step"]].goal
        # A hop needs a supporting fact from the previous search.
        last = max(state["results"], key=lambda result: result.job.job_id)
        context = evidence_context(last.chunks)
        if not context:
            return {"blocked_hop": True, "next_step": len(plan.steps)}
        resolved = invoke(resolver, HOP_PROMPT, {
            "question": state["question"],
            "next_goal": goal,
            "previous_search_goal": last.job.goal,
            "previous_evidence": context,
        })
        if (not valid_hop(resolved, {c["id"]: c["content"] for c in context}) or
                search_key(resolved.tool, resolved.query) in state["attempted"]):
            return {"blocked_hop": True, "next_step": len(plan.steps)}
        return {
            "pending": [PlannedSearch(goal=goal, query=resolved.query.strip(),
                                      tool=resolved.tool)],
            "next_step": state["next_step"] + 1,
        }

    def after_hop(state: ComplexState) -> str:
        return "grade" if state["blocked_hop"] else "dispatch"

    def grade(state: ComplexState) -> dict:
        chunks = state["candidates"]
        if not chunks:
            return {"evidence": [], "sufficient": False,
                    "missing_information": "No evidence was retrieved."}
        result = invoke(grader, COMPLEX_GRADE_PROMPT, {
            "question": state["question"],
            "plan_goals": [step.goal for step in state["plan"].steps],
            "blocked_dependent_search": state["blocked_hop"],
            "candidates": evidence_context(chunks),
        })
        mapping = {f"S{i}": c for i, c in enumerate(chunks, 1)}
        if result is None or any(i not in mapping for i in result.relevant_ids):
            return {"stop_reason": "invalid_grade", "evidence": [], "sufficient": False}
        selected = [mapping[i] for i in dict.fromkeys(result.relevant_ids)]
        return {"evidence": selected,
                "sufficient": bool(selected) and result.sufficient_evidence,
                "missing_information": result.missing_information[:1000]}

    def after_grade(state: ComplexState) -> str:
        if state["stop_reason"]:
            return "fallback"
        if state["sufficient"]:
            return "generate"
        return "rewrite" if state["attempts"] < max_searches else "fallback"

    def rewrite(state: ComplexState) -> dict:
        result = invoke(rewriter, CORRECTIVE_PROMPT, {
            "question": state["question"],
            "attempted": state["attempted"],
            "missing_information": state["missing_information"],
            "accepted_evidence": evidence_context(state["evidence"]),
        })
        query = result.query.strip() if result is not None else ""
        if not query or len(query) > 4000:
            return {"stop_reason": "invalid_rewrite"}
        if search_key(result.tool, query) in state["attempted"]:
            return {"stop_reason": "repeated_query"}
        return {"pending": [PlannedSearch(goal="Fill evidence gap", query=query,
                                          tool=result.tool)]}

    def after_rewrite(state: ComplexState) -> str:
        return "fallback" if state["stop_reason"] else "dispatch"

    def generate(state: ComplexState) -> dict:
        response = generator.generate(state["question"], state["evidence"])
        return {"response": response, "stop_reason":
                "answered" if response.status == "answered" else "generation_rejected"}

    def fallback(state: ComplexState) -> dict:
        return {"response": insufficient_answer(),
                "stop_reason": state["stop_reason"] or "budget_exhausted"}

    graph = StateGraph(ComplexState)
    graph.add_node("plan", plan)
    graph.add_node("dispatch", dispatch)
    graph.add_node("retrieve_worker", retrieve_worker, input_schema=WorkerState)
    graph.add_node("merge", merge)
    graph.add_node("resolve_hop", resolve_hop)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", generate)
    graph.add_node("fallback", fallback)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "dispatch")
    graph.add_conditional_edges("dispatch", fan_out, ["retrieve_worker"])
    graph.add_edge("retrieve_worker", "merge")
    graph.add_conditional_edges("merge", after_merge, {
        "resolve_hop": "resolve_hop", "grade": "grade",
    })
    graph.add_conditional_edges("resolve_hop", after_hop, {
        "grade": "grade", "dispatch": "dispatch",
    })
    graph.add_conditional_edges("grade", after_grade, {
        "generate": "generate", "rewrite": "rewrite", "fallback": "fallback",
    })
    graph.add_conditional_edges("rewrite", after_rewrite, {
        "dispatch": "dispatch", "fallback": "fallback",
    })
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)
    return graph.compile()
