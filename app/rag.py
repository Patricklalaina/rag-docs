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

from .store import Hit, StoredDocument, VectorStore

log = logging.getLogger("rag_docs.rag")

NO_ANSWER_FR = "Je ne trouve pas cette information dans les documents."
NO_ANSWER_EN = "I can't find this information in the documents."
NO_DOCUMENTS_FR = (
    "Aucun document n'est disponible pour l'instant : importez un fichier dans le panneau Documents, "
    "puis posez votre question."
)
NO_DOCUMENTS_EN = "There are no documents yet: upload a file, then ask your question."

SYSTEM_PROMPT = f"""You answer questions about the user's documents,
using ONLY the document list and the numbered excerpts below.

Rules:
- Use only facts stated in the document list or the excerpts. Never use outside knowledge and never guess.
- After each sentence that uses an excerpt, cite it with its number in square brackets, e.g. [1] or [2][3].
- Questions about the documents themselves ("which document is this?", "what do you see?", "summarize it")
  are valid: answer them from the document list and the excerpts (name, type of document, main content).
- If the list and the excerpts don't contain the answer, reply with exactly one sentence:
  "{NO_ANSWER_FR}" if the question is in French, otherwise "{NO_ANSWER_EN}"
- Answer in the language of the question. Be concise: a short paragraph, or a list when there are several items.
- Earlier messages are only there to understand follow-up questions ("and the second one?");
  facts still have to come from the list and the excerpts.

Documents available (newest first):
{{catalog}}

Excerpts:
{{context}}"""

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), MessagesPlaceholder("history"), ("human", "{question}")]
)

MAX_HISTORY_TURNS = 6
MAX_CATALOG = 20

_THINK = re.compile(r"<think>[\s\S]*?</think>")
_CITE = re.compile(r"\[(\d{1,2})\]")


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.filename}, part {h.chunk_index + 1})\n{h.content}" for i, h in enumerate(hits, 1))


def format_catalog(docs: list[StoredDocument]) -> str:
    lines = [
        f"- {d.filename} ({d.chunk_count} parts, "
        + ("uploaded by this user for a trial" if d.session_id else "shared demo document")
        + ")"
        for d in docs[:MAX_CATALOG]
    ]
    if len(docs) > MAX_CATALOG:
        lines.append(f"- … and {len(docs) - MAX_CATALOG} more")
    return "\n".join(lines)


_FR = {
    "quel",
    "quelle",
    "quels",
    "quelles",
    "comment",
    "pourquoi",
    "est-ce",
    "est",
    "le",
    "la",
    "les",
    "des",
    "du",
    "de",
    "un",
    "une",
    "qui",
    "quoi",
    "où",
    "que",
    "qu",
    "ce",
    "cet",
    "cette",
    "ces",
    "tu",
    "vous",
    "je",
    "il",
    "elle",
    "et",
    "ou",
    "dans",
    "sur",
    "pour",
    "avec",
    "mon",
    "ma",
    "mes",
    "ton",
    "ta",
    "tes",
    "son",
    "sa",
    "ses",
    "au",
    "aux",
    "moi",
    "liste",
    "donne",
    "résume",
    "explique",
    "peux",
    "vois",
    "fais",
}
_EN = {
    "the",
    "what",
    "which",
    "who",
    "where",
    "why",
    "how",
    "is",
    "are",
    "was",
    "of",
    "and",
    "to",
    "in",
    "for",
    "with",
    "my",
    "your",
    "this",
    "that",
    "these",
    "can",
    "you",
    "do",
    "does",
    "list",
    "me",
    "best",
    "give",
    "summarize",
    "explain",
    "show",
    "about",
}


def looks_french(text: str) -> bool:
    """French unless the question reads as English: the interface is French."""
    words = re.findall(r"[a-zà-ÿ]+(?:-[a-zà-ÿ]+)?", text.lower().replace("'", " ").replace("’", " "))
    fr = sum(w in _FR for w in words) + 2 * bool(re.search(r"[à-ÿ]", text.lower()))
    en = sum(w in _EN for w in words)
    return fr >= en


def is_no_answer(text: str) -> bool:
    t = text.strip().strip('"').strip()
    return t.startswith(NO_ANSWER_FR[:30]) or t.startswith(NO_ANSWER_EN[:30])


@dataclass
class Answer:
    text: str
    sources: list[tuple[int, Hit]]  # (ref shown in the answer, chunk)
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
        """Chunks above MIN_SCORE; when none pass, the best ones plus each document's opening.

        Questions about the documents themselves ("which document is this?",
        "summarize it") are far, in vector space, from any passage of the
        document, so a strict threshold would answer "not found". The fallback
        still lets the model see what the documents are; the prompt keeps it
        from answering what the excerpts don't say.
        """
        k = k or self.top_k
        hits = self.store.search(self.embeddings.embed_query(question), k, session_id)
        relevant = [h for h in hits if h.score >= self.min_score]
        if relevant:
            return relevant
        seen = {(h.document_id, h.chunk_index) for h in hits}
        openings = [h for h in self.store.first_chunks(k, session_id) if (h.document_id, h.chunk_index) not in seen]
        return (openings + hits)[: k + 2]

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

    @staticmethod
    def _cited(text: str, hits: list[Hit]) -> list[tuple[int, Hit]]:
        """Sources for the answer: the cited excerpts, keeping their numbers."""
        if is_no_answer(text):
            return []
        refs = {int(n) for n in _CITE.findall(text)}
        numbered = list(enumerate(hits, 1))
        cited = [(i, h) for i, h in numbered if i in refs]
        return cited or numbered

    def answer(
        self,
        question: str,
        k: int | None = None,
        history: list[tuple[str, str]] | None = None,
        session_id: str | None = None,
    ) -> Answer:
        history = history or []
        docs = self.store.list_documents(session_id)
        if not docs:
            # Nothing to search: answer without spending an LLM call.
            return Answer(NO_DOCUMENTS_FR if looks_french(question) else NO_DOCUMENTS_EN, [], None)
        hits = self.retrieve(self._search_query(question, history), k, session_id)
        if not hits:
            return Answer(NO_ANSWER_FR if looks_french(question) else NO_ANSWER_EN, [], None)

        inputs = {
            "catalog": format_catalog(docs),
            "context": format_context(hits),
            "question": question,
            "history": self._history_messages(history),
        }
        # Free OpenRouter models occasionally return an empty message; another
        # attempt usually lands on a model that answers.
        for attempt in range(1, self.attempts + 1):
            text = _THINK.sub("", self.chain.invoke(inputs)).strip()
            if text:
                return Answer(text, self._cited(text, hits), getattr(self.llm, "model_name", None))
            log.warning("Empty LLM answer (attempt %d/%d)", attempt, self.attempts)
        raise EmptyAnswer("The language model returned an empty answer.")


class EmptyAnswer(RuntimeError):
    pass
