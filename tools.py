"""Инструменты агента DeskPilot."""

from __future__ import annotations

import json
from pathlib import Path

from llm_client import get_model, make_client
from paths import TICKETS_DIR
from prompts import BASELINE_REPLY_SYSTEM
from rag import get_kb_article, search_kb
from schema import DraftReply

_client = None
_tickets_cache: dict[str, str] | None = None
_triage_cache: dict | None = None


def _llm():
    global _client
    if _client is None:
        _client = make_client()
    return _client


def load_tickets_index() -> dict[str, str]:
    global _tickets_cache
    if _tickets_cache is None:
        _tickets_cache = {}
        for p in sorted(TICKETS_DIR.glob("ticket_*.txt")):
            _tickets_cache[p.stem] = p.read_text(encoding="utf-8")
    return _tickets_cache


def set_triage_cache(triage: list[dict]) -> None:
    global _triage_cache
    _triage_cache = {t["ticket_id"]: t for t in triage}


def tool_search_kb(query: str, top_k: int = 5) -> dict:
    hits = search_kb(query, top_k=top_k)
    return {"query": query, "results": hits}


def tool_get_kb_article(kb_id: str) -> dict:
    return get_kb_article(kb_id)


def tool_get_ticket(ticket_id: str) -> dict:
    tickets = load_tickets_index()
    if ticket_id not in tickets:
        return {"error": f"ticket not found: {ticket_id}"}
    return {"ticket_id": ticket_id, "text": tickets[ticket_id]}


def tool_get_similar_tickets(category: str, limit: int = 3) -> dict:
    if _triage_cache is None:
        return {"error": "triage not loaded; run pipeline first"}
    same = [t for t in _triage_cache.values() if t.get("category") == category]
    same.sort(key=lambda x: x["ticket_id"])
    samples = []
    for t in same[:limit]:
        text = load_tickets_index().get(t["ticket_id"], "")[:300]
        samples.append(
            {
                "ticket_id": t["ticket_id"],
                "severity": t.get("severity"),
                "summary": t.get("summary"),
                "excerpt": text,
            }
        )
    return {"category": category, "samples": samples}


def tool_draft_reply(
    ticket_id: str,
    kb_ids: list[str],
    tone: str = "professional",
    ticket_text: str | None = None,
    retrieved_chunks: list[str] | None = None,
) -> dict:
    tickets = load_tickets_index()
    text = ticket_text or tickets.get(ticket_id, "")
    if not text:
        return {"error": f"ticket not found: {ticket_id}"}

    kb_parts = []
    for kid in kb_ids:
        art = get_kb_article(kid)
        if "text" in art:
            kb_parts.append(f"### {kid}\n{art['text'][:4000]}")
    if retrieved_chunks:
        kb_parts.extend(retrieved_chunks[:3])

    ctx = "\n\n".join(kb_parts) or "(KB пуст — используй только search_kb)"
    prompt = (
        f"Тикет {ticket_id}:\n{text}\n\n"
        f"KB контекст:\n{ctx}\n\n"
        f"Тон: {tone}. Сформируй DraftReply с citations (quote — подстрока из KB)."
    )
    try:
        draft: DraftReply = _llm().chat.completions.create(
            model=get_model(),
            response_model=DraftReply,
            max_retries=3,
            temperature=0.2,
            messages=[
                {"role": "system", "content": BASELINE_REPLY_SYSTEM},
                {"role": "user", "content": prompt},
            ],
        )
        draft.ticket_id = ticket_id
        return draft.model_dump()
    except Exception as e:
        return {"error": str(e)}


TOOLS_IMPL = {
    "search_kb": lambda query, top_k=5: tool_search_kb(query, top_k),
    "get_kb_article": tool_get_kb_article,
    "get_ticket": tool_get_ticket,
    "get_similar_tickets": lambda category, limit=3: tool_get_similar_tickets(category, limit),
    "draft_reply": tool_draft_reply,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": "RAG search in CloudHost knowledge base",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_kb_article",
            "description": "Full KB article by kb_id",
            "parameters": {
                "type": "object",
                "properties": {"kb_id": {"type": "string"}},
                "required": ["kb_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket",
            "description": "Original ticket text",
            "parameters": {
                "type": "object",
                "properties": {"ticket_id": {"type": "string"}},
                "required": ["ticket_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_similar_tickets",
            "description": "Few-shot similar tickets by category",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "limit": {"type": "integer", "default": 3},
                },
                "required": ["category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draft_reply",
            "description": "Structured draft reply with KB citations",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                    "kb_ids": {"type": "array", "items": {"type": "string"}},
                    "tone": {"type": "string", "default": "professional"},
                },
                "required": ["ticket_id", "kb_ids"],
            },
        },
    },
]
