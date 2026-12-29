import json
from langchain_core.messages import SystemMessage, HumanMessage
from app.prompts.rag import RAG_SYSTEM_PROMPT
from app.schemas import GroundedAnswer, ChatResponse, AuthorizedSearch, RetrievedChunk
from app.services.answers import build_response, insufficient_answer


class RAGService:
    def __init__(self, retriever, model):
        self.retriever = retriever
        self.generator = model.with_structured_output(GroundedAnswer)

    def answer(self, question: str, filters: AuthorizedSearch | None = None) -> ChatResponse:
        chunks = self.retriever.retrieve(query=question, filters=filters)
        return self.generate(question, chunks)

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> ChatResponse:
        if not chunks:
            return insufficient_answer()
        evidence = {f"S{index}": chunk for index, chunk in enumerate(chunks, start=1)}
        context = [{"id": evidence_id, "source": chunk.source,
                    "page": chunk.page, "content": chunk.text}
                   for evidence_id, chunk in evidence.items()]
        messages = [
            SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps({"question": question, "evidence": context},
                                           ensure_ascii=False)),
        ]
        generated = self.generator.invoke(messages)
        if generated is None:
            return insufficient_answer()
        return build_response(generated, evidence)
