import json
from uuid import uuid4
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from app.agent.state import AgentState
from app.agent.schemas import EvidenceGrade, QueryRewrite
from app.agent.prompts import PLAN_PROMPT, GRADE_PROMPT, REWRITE_PROMPT
from app.agent.tools import make_search_tool
from app.retrieval.context_selector import select_context
from app.schemas import RetrievedChunk
from app.services.answers import insufficient_answer


def normalize_query(query: str) -> str:
    return " ".join(query.split()).casefold()


def evidence_context(chunks: list[RetrievedChunk]) -> list[dict]:
    return [
        {"id": f"S{i}", "source": c.source, "page": c.page, "content": c.text}
        for i, c in enumerate(chunks, 1)
    ]


def build_agent_graph(retriever, model, generator, *,
                      max_attempts: int = 3, max_chunks: int = 12,
                      max_chars: int = 12000):
    if max_attempts < 1 or max_chunks < 1 or max_chars < 1:
        raise ValueError("Agent limits must be positive")

    search_tool = make_search_tool(retriever)
    planner = model.bind_tools([search_tool])
    grader = model.with_structured_output(EvidenceGrade)
    rewriter = model.with_structured_output(QueryRewrite)

    def schedule_search(state: AgentState, query: str) -> dict:
        # Application schedules exactly one allowed call and counts it before
        # execution. It never forwards arbitrary model-supplied tool arguments.
        return {
            "search_query": query,
            "attempted_queries": [*state["attempted_queries"], query],
            "attempts": state["attempts"] + 1,
            "messages": [AIMessage(content="", tool_calls=[{
                "name": search_tool.name,
                "args": {"query": query},
                "id": str(uuid4()),
                "type": "tool_call",
            }])],
        }

    def plan(state: AgentState) -> dict:
        reply = planner.invoke([
            SystemMessage(content=PLAN_PROMPT),
            HumanMessage(content=state["question"]),
        ])
        calls = reply.tool_calls
        # With one read-only business tool, searching the original question is
        # the safe deterministic default if the model emits an invalid plan.
        query = state["question"]
        if len(calls) == 1 and calls[0]["name"] == search_tool.name:
            args = calls[0]["args"]
            proposed = args.get("query")
            if set(args) == {"query"} and isinstance(proposed, str):
                if proposed.strip() and len(proposed.strip()) <= 4000:
                    query = proposed.strip()
        return schedule_search(state, query)

    def collect(state: AgentState) -> dict:
        message = state["messages"][-1]
        if not isinstance(message, ToolMessage) or not isinstance(message.artifact, list):
            raise RuntimeError("Search tool returned an invalid artifact")
        new = [RetrievedChunk.model_validate(item) for item in message.artifact]
        # Preserve useful evidence across attempts. Interleave old and new so
        # new retrievals cannot automatically crowd out all prior evidence.
        old = state["evidence"]
        merged = []
        for index in range(max(len(old), len(new))):
            if index < len(old):
                merged.append(old[index])
            if index < len(new):
                merged.append(new[index])
        candidates = select_context(merged, max_chunks, max_chars)
        return {"candidates": candidates}

    def grade(state: AgentState) -> dict:
        candidates = state["candidates"]
        if not candidates:
            return {"evidence": [], "sufficient": False,
                    "missing_information": "No evidence was retrieved."}
        context = evidence_context(candidates)
        result = grader.invoke([
            SystemMessage(content=GRADE_PROMPT),
            HumanMessage(content=json.dumps({
                "question": state["question"], "candidates": context
            }, ensure_ascii=False)),
        ])
        mapping = {f"S{i}": c for i, c in enumerate(candidates, 1)}
        if result is None or any(i not in mapping for i in result.relevant_ids):
            return {"evidence": [], "sufficient": False,
                    "stop_reason": "invalid_grade"}
        selected = [mapping[i] for i in dict.fromkeys(result.relevant_ids)]
        return {
            "evidence": selected,
            "sufficient": bool(selected) and result.sufficient_evidence,
            "missing_information": result.missing_information[:1000],
        }

    def after_grade(state: AgentState) -> str:
        if state["stop_reason"]:
            return "fallback"
        if state["sufficient"]:
            return "generate"
        if state["attempts"] >= max_attempts:
            return "fallback"
        return "rewrite"

    def rewrite(state: AgentState) -> dict:
        result = rewriter.invoke([
            SystemMessage(content=REWRITE_PROMPT),
            HumanMessage(content=json.dumps({
                "question": state["question"],
                "attempted_queries": state["attempted_queries"],
                "missing_information": state["missing_information"],
                "accepted_evidence": evidence_context(state["evidence"]),
            }, ensure_ascii=False)),
        ])
        query = result.query.strip() if result is not None else ""
        if not query or len(query) > 4000:
            return {"stop_reason": "invalid_rewrite"}
        if normalize_query(query) in {normalize_query(q) for q in state["attempted_queries"]}:
            return {"stop_reason": "repeated_query"}
        return schedule_search(state, query)

    def after_rewrite(state: AgentState) -> str:
        return "fallback" if state["stop_reason"] else "tools"

    def generate(state: AgentState) -> dict:
        response = generator.generate(state["question"], state["evidence"])
        return {"response": response, "stop_reason":
                "answered" if response.status == "answered" else "generation_rejected"}

    def fallback(state: AgentState) -> dict:
        return {"response": insufficient_answer(),
                "stop_reason": state["stop_reason"] or "budget_exhausted"}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("tools", ToolNode([search_tool], handle_tool_errors=False))
    graph.add_node("collect", collect)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", generate)
    graph.add_node("fallback", fallback)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "tools")
    graph.add_edge("tools", "collect")
    graph.add_edge("collect", "grade")
    graph.add_conditional_edges("grade", after_grade, {
        "generate": "generate", "rewrite": "rewrite", "fallback": "fallback"
    })
    graph.add_conditional_edges("rewrite", after_rewrite, {
        "tools": "tools", "fallback": "fallback"
    })
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)
    return graph.compile()
