"""Проверка ghost-цитат и выдуманных чисел."""

from __future__ import annotations

import json
import re

from paths import HALLUCINATION_REPORT_PATH, TICKETS_DIR, ensure_dirs
from rag import get_kb_article, search_kb


_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")


def _extract_numbers(text: str) -> set[str]:
    nums = set()
    for m in _NUM_RE.findall(text):
        nums.add(m.replace(",", "."))
    return nums


def _norm_text(s: str) -> str:
    s = re.sub(r"\*+", "", s.lower())
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def check_kb_quote(quote: str, kb_id: str, retrieved_chunks: list[str] | None = None) -> bool:
    if not quote or len(quote.strip()) < 5:
        return True
    q = _norm_text(quote)
    if retrieved_chunks:
        for chunk in retrieved_chunks:
            if q in _norm_text(chunk):
                return True
    art = get_kb_article(kb_id)
    if "text" in art and q in _norm_text(art["text"]):
        return True
    hits = search_kb(quote[:80], top_k=3)
    for h in hits:
        if h["kb_id"] == kb_id and q in _norm_text(h["text"]):
            return True
    return False


def check_customer_quote(quote: str, ticket_text: str) -> bool:
    return not quote or quote in ticket_text


def check_reply(
    draft: dict,
    ticket_text: str,
    retrieved_chunks: list[str] | None = None,
) -> dict:
    ghost_kb = []
    ghost_customer = []
    for cit in draft.get("citations", []):
        q = cit.get("quote", "")
        kb_id = cit.get("kb_id", "")
        if not check_kb_quote(q, kb_id, retrieved_chunks):
            ghost_kb.append({"kb_id": kb_id, "quote": q[:120]})

    reply_text = draft.get("reply_text", "")
    kb_nums: set[str] = set()
    for cit in draft.get("citations", []):
        art = get_kb_article(cit.get("kb_id", ""))
        if "text" in art:
            kb_nums |= _extract_numbers(art["text"])
        if retrieved_chunks:
            for ch in retrieved_chunks:
                kb_nums |= _extract_numbers(ch)

    ticket_nums = _extract_numbers(ticket_text)
    allowed = kb_nums | ticket_nums
    reply_nums = _extract_numbers(reply_text)
    invented = sorted(n for n in reply_nums if n not in allowed and n not in {"1", "2", "3"})

    return {
        "ghost_kb_quotes": ghost_kb,
        "ghost_customer_quotes": ghost_customer,
        "invented_numbers": invented,
        "ghost_kb_count": len(ghost_kb),
    }


def run_hallucination_report(replies: list[dict]) -> dict:
    total_citations = 0
    ghost_kb = 0
    ghost_customer = 0
    invented_numbers = 0
    details = []

    for rep in replies:
        tid = rep.get("ticket_id")
        draft = rep.get("draft")
        if not draft:
            continue
        ticket_path = TICKETS_DIR / f"{tid}.txt"
        ticket_text = ticket_path.read_text(encoding="utf-8") if ticket_path.exists() else ""
        total_citations += len(draft.get("citations", []))
        chk = check_reply(draft, ticket_text)
        ghost_kb += chk["ghost_kb_count"]
        invented_numbers += len(chk["invented_numbers"])
        if chk["ghost_kb_quotes"] or chk["invented_numbers"]:
            details.append({"ticket_id": tid, **chk})

    ghost_rate = round(100.0 * ghost_kb / max(1, total_citations), 2)
    report = {
        "total_citations_checked": total_citations,
        "ghost_kb_quotes": ghost_kb,
        "ghost_customer_quotes": ghost_customer,
        "invented_numbers": invented_numbers,
        "ghost_rate_pct": ghost_rate,
        "details": details[:10],
    }
    ensure_dirs()
    HALLUCINATION_REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
