from typing import List, Tuple

from src.schemas import Evidence

SYSTEM_PROMPT = (
    "You answer questions using the numbered passages provided. "
    "Be concise: 2 to 4 sentences. "
    "If the passages do not contain the answer, say so."
)


class RAGGenerator:
    """Standard RAG: retrieve passages for the question, then answer."""

    def __init__(self, retriever, llm, k: int = 5):
        self.retriever = retriever
        self.llm = llm
        self.k = k

    def answer(self, question: str) -> Tuple[str, List[Evidence]]:
        evidence = self.retriever.search(question, self.k)
        context = "\n".join(f"[{i}] {e.text}" for i,
                            e in enumerate(evidence, start=1))
        prompt = f"Passages:\n{context}\n\nQuestion: {question}"
        return self.llm.generate(prompt, system=SYSTEM_PROMPT), evidence
