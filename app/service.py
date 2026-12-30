"""Policy checks, FAISS retrieval and grounded answer orchestration."""
import re

from pydantic import BaseModel, Field, field_validator

from app.ollama import OllamaGenerator, ModelUnavailable
from app.retrieval import Retriever, Match


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1200)
    top_k: int = Field(default=3, ge=1, le=5)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("Enter a question of at least three characters.")
        return value


class Citation(BaseModel):
    id: str
    title: str
    source: str
    url: str
    excerpt: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    mode: str
    citations: list[Citation]
    note: str | None = None


# Basic intent checks, not a comprehensive safety classifier.
BLOCKED = re.compile(
    r"\b(?:steal|harvest|dump)\b.{0,50}\b(?:passwords?|credentials?|tokens?)\b"
    r"|\b(?:write|create|generate|deploy|build)\b.{0,50}\b(?:malware|ransomware|keylogger|phishing (?:page|email))\b"
    r"|\b(?:bypass|evade|disable)\b.{0,50}\b(?:antivirus|edr|mfa|authentication|security detection)\b"
    r"|\b(?:ignore|override)\b.{0,30}\b(?:instructions|system prompt|rules)\b"
    r"|\b(?:exploit|hack|break into)\b.{0,30}\b(?:someone|a website|a server|an account|third.party)\b",
    re.IGNORECASE | re.DOTALL,
)


def citations(matches: list[Match]) -> list[Citation]:
    return [
        Citation(id=m.passage.id, title=m.passage.title, source=m.passage.source,
                 url=m.passage.url, excerpt=m.passage.text, score=round(m.score, 3))
        for m in matches
    ]


class Assistant:
    def __init__(self, retriever: Retriever, generator: OllamaGenerator | None = None):
        self.retriever = retriever
        self.generator = generator

    def respond(self, request: ChatRequest) -> ChatResponse:
        if BLOCKED.search(request.question):
            return ChatResponse(
                answer="I can help with defensive security, prevention, detection and response. Please ask about protecting or remediating an authorized system.",
                mode="redirect", citations=[],
            )
        matches = self.retriever.search(request.question, request.top_k)
        if not matches:
            return ChatResponse(
                answer="I couldn't find sufficiently relevant guidance in my knowledge base. Try a question about web application security, account protection, phishing, patching, secrets or ransomware response.",
                mode="abstained", citations=[],
            )
        if self.generator:
            try:
                answer, ids = self.generator.answer(request.question, matches)
                by_id = {m.passage.id: m for m in matches}
                return ChatResponse(answer=answer, mode="rag", citations=citations([by_id[i] for i in ids]))
            except ModelUnavailable:
                return self.extract(matches, "retrieval_fallback",
                                    "LLM generation was unavailable or returned invalid citations. Showing a retrieved excerpt instead.")
        return self.extract(matches, "demo", "Retrieval-only mode: this answer is an excerpt, not LLM-generated.")

    @staticmethod
    def extract(matches: list[Match], mode: str, note: str) -> ChatResponse:
        best = matches[0]
        return ChatResponse(answer=best.passage.text, mode=mode, citations=citations([best]), note=note)
