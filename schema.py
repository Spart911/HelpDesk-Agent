"""Pydantic-схемы DeskPilot / CloudHost."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from paths import list_kb_ids

Category = Literal["bug", "billing", "howto", "access", "incident"]
SupportAction = Literal["supported", "weakly_supported", "not_supported"]


class Ticket(BaseModel):
    ticket_id: str
    category: Category
    severity: int = Field(ge=1, le=5)
    summary: str
    entities: list[str] = Field(default_factory=list)
    customer_quotes: list[str] = Field(default_factory=list)
    persona_id: str | None = None

    @field_validator("severity")
    @classmethod
    def severity_in_range(cls, v: int) -> int:
        if not 1 <= v <= 5:
            raise ValueError("severity must be 1..5")
        return v

    @model_validator(mode="after")
    def incident_requires_high_severity(self) -> Ticket:
        if self.category == "incident" and self.severity < 4:
            return self.model_copy(update={"severity": 4})
        return self


class KBCitation(BaseModel):
    kb_id: str
    quote: str

    @field_validator("kb_id")
    @classmethod
    def kb_must_exist(cls, v: str) -> str:
        known = set(list_kb_ids())
        if known and v not in known:
            raise ValueError(f"unknown kb_id: {v}")
        return v


class DraftReply(BaseModel):
    ticket_id: str
    reply_text: str
    citations: list[KBCitation] = Field(default_factory=list)
    suggested_actions: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("confidence")
    @classmethod
    def confidence_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence must be 0..1")
        return v


class CriterionScore(BaseModel):
    name: str
    score: float = Field(ge=0.0, le=1.0)
    rationale: str
    action: SupportAction


class JudgeVerdict(BaseModel):
    overall_score: float = Field(ge=0.0, le=1.0)
    criteria: list[CriterionScore]
    rewrite_hint: str | None = None


class RAGAnswer(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    quotes: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


def validate_customer_quotes(ticket_text: str, quotes: list[str]) -> list[str]:
    """Проверка ghost-цитат клиента на этапе IE."""
    bad = [q for q in quotes if q and q not in ticket_text]
    if bad:
        raise ValueError(f"customer_quotes not in ticket text: {bad[:2]}")
    return quotes
