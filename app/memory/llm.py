import json
from langchain_core.messages import SystemMessage, HumanMessage
from app.memory.schemas import ContextDecision, ConversationSummary, MemoryTurn
from app.memory.prompts import CONTEXT_PROMPT, SUMMARY_PROMPT
from app.memory.store import ConversationSnapshot


class ConversationLLM:
    def __init__(self, model):
        self.contextualizer = model.with_structured_output(ContextDecision)
        self.summarizer = model.with_structured_output(ConversationSummary)

    def resolve(self, question: str, snapshot: ConversationSnapshot) -> ContextDecision:
        result = self.contextualizer.invoke([
            SystemMessage(content=CONTEXT_PROMPT),
            HumanMessage(content=json.dumps({
                "current_question": question,
                "summary": snapshot.summary,
                "recent_turns": [turn.model_dump() for turn in snapshot.turns],
                "older_context_may_be_incomplete": snapshot.summary_degraded,
            }, ensure_ascii=False)),
        ])
        if result is None:
            raise RuntimeError("Contextualizer returned no decision")
        return result

    def summarize(self, previous: str, dropped: tuple[MemoryTurn, ...],
                  max_chars: int) -> str:
        result = self.summarizer.invoke([
            SystemMessage(content=SUMMARY_PROMPT),
            HumanMessage(content=json.dumps({
                "previous_summary": previous,
                "older_turns": [turn.model_dump() for turn in dropped],
                "max_chars": max_chars,
            }, ensure_ascii=False)),
        ])
        if result is None:
            raise RuntimeError("Summarizer returned no summary")
        return result.summary
