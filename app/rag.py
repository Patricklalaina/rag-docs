"""Retrieval + generation, wired with LangChain (prompt | chat model | parser)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from .store import Hit, VectorStore

log = logging.getLogger("rag_docs.rag")

NO_ANSWER_FR = "Je ne trouve pas cette information dans les documents."
NO_ANSWER_EN = "I can't find this information in the documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered excerpts below, taken from the user's documents.

Rules:
- Use only facts stated in the excerpts. Never use outside knowledge and never guess.
- After each sentence that uses an excerpt, cite it with its number in square brackets, e.g. [1] or [2][3].
- If the excerpts don't contain the answer, reply with exactly one sentence:
  "{NO_ANSWER_FR}" if the question is in French, otherwise "{NO_ANSWER_EN}"
- Answer in the language of the question. Be concise: a short paragraph, or a list when there are several items.
- Earlier messages are only there to understand follow-up questions ("and the second one?");
  facts still have to come from the excerpts.

Excerpts:
{{context}}"""

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), MessagesPlaceholder("history"), ("human", "{question}")]
)

MAX_HISTORY_TURNS = 6

_THINK = re.compile(r"<think>[\s\S]*?</think>")


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.filename}, part {h.chunk_index + 1})\n{h.content}" for i, h in enumerate(hits, 1))


def looks_french(text: str) -> bool:
    words = set(re.findall(r"[a-zà-ÿ']+", text.lower()))
    return bool(
        words
        & {
            "quel",
            "quelle",
            "quels",
            "quelles",
            "comment",
            "pourquoi",
            "est-ce",
            "le",
            "la",
            "les",
            "des",
            "du",
            "une",
            "qui",
            "quoi",
            "où",
        }
    )


@dataclass
class Answer:
    text: str
    hits: list[Hit]
    model: str | None


class RagPipeline:
    def __init__(
        self,
        store: VectorStore,
        embeddings: Embeddings,
        llm: BaseChatModel,
        top_k: int = 4,
        min_score: float = 0.25,
        attempts: int = 2,
    ):
        self.store = store
        self.embeddings = embeddings
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.attempts = attempts
        self.chain = PROMPT | llm | StrOutputParser()

    def retrieve(self, question: str, k: int | None = None, session_id: str | None = None) -> list[Hit]:
        vector = self.embeddings.embed_query(question)
        hits = self.store.search(vector, k or self.top_k, session_id)
        return [h for h in hits if h.score >= self.min_score]

    @staticmethod
    def _history_messages(history: list[tuple[str, str]]) -> list[BaseMessage]:
        turns = history[-MAX_HISTORY_TURNS:]
        return [HumanMessage(c) if role == "user" else AIMessage(c) for role, c in turns]

    @staticmethod
    def _search_query(question: str, history: list[tuple[str, str]]) -> str:
        # A follow-up like "and the second one?" says little on its own: search
        # with the previous question too.
        previous = next((c for role, c in reversed(history) if role == "user"), "")
        return f"{previous}\n{question}" if previous else question

    def answer(
        self,
        question: str,
        k: int | None = None,
        history: list[tuple[str, str]] | None = None,
        session_id: str | None = None,
    ) -> Answer:
        history = history or []
        hits = self.retrieve(self._search_query(question, history), k, session_id)
        if not hits:
            # Nothing relevant: answer without spending an LLM call.
            return Answer(NO_ANSWER_FR if looks_french(question) else NO_ANSWER_EN, [], None)

        inputs = {"context": format_context(hits), "question": question, "history": self._history_messages(history)}
        # Free OpenRouter models occasionally return an empty message; another
        # attempt usually lands on a model that answers.
        for attempt in range(1, self.attempts + 1):
            text = _THINK.sub("", self.chain.invoke(inputs)).strip()
            if text:
                return Answer(text, hits, getattr(self.llm, "model_name", None))
            log.warning("Empty LLM answer (attempt %d/%d)", attempt, self.attempts)
        raise EmptyAnswer("The language model returned an empty answer.")


class EmptyAnswer(RuntimeError):
    pass
