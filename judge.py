"""LLM-as-judge для черновиков ответов."""

from __future__ import annotations

import json

from llm_client import estimate_cost, get_model, make_client
from paths import JUDGE_REPORT_PATH, ensure_dirs
from prompts import JUDGE_SYSTEM
from schema import DraftReply, JudgeVerdict, Ticket


def judge_reply(
    ticket: Ticket | dict,
    draft: DraftReply | dict,
    kb_context: str = "",
    *,
    retry: bool = True,
) -> tuple[JudgeVerdict, dict]:
    client = make_client()
    model = get_model()

    if isinstance(ticket, dict):
        ticket = Ticket.model_validate(ticket)
    if isinstance(draft, dict):
        draft = DraftReply.model_validate(draft)

    user = (
        f"Тикет:\n{json.dumps(ticket.model_dump(), ensure_ascii=False)}\n\n"
        f"Черновик ответа:\n{json.dumps(draft.model_dump(), ensure_ascii=False)}\n\n"
        f"KB контекст:\n{kb_context[:6000]}"
    )

    verdict, resp = client.chat.completions.create(
        model=model,
        response_model=JudgeVerdict,
        max_retries=3,
        temperature=0.0,
        with_completion=True,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ],
    )

    u = getattr(resp, "usage", None)
    meta = {
        "prompt_tokens": u.prompt_tokens if u else 0,
        "completion_tokens": u.completion_tokens if u else 0,
        "cost_usd": estimate_cost(u.prompt_tokens, u.completion_tokens) if u else 0.0,
    }

    if retry and verdict.overall_score < 0.7 and verdict.rewrite_hint:
        user2 = user + f"\n\nПерепиши оценку с учётом: {verdict.rewrite_hint}"
        verdict, resp2 = client.chat.completions.create(
            model=model,
            response_model=JudgeVerdict,
            max_retries=2,
            temperature=0.0,
            with_completion=True,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user2},
            ],
        )
        u2 = getattr(resp2, "usage", None)
        if u2:
            meta["prompt_tokens"] += u2.prompt_tokens
            meta["completion_tokens"] += u2.completion_tokens
            meta["cost_usd"] += estimate_cost(u2.prompt_tokens, u2.completion_tokens)
        meta["retried"] = True

    return verdict, meta


def judge_batch(
    triage: list[dict],
    replies: list[dict],
    kb_snippets: dict[str, str] | None = None,
) -> dict:
    triage_by_id = {t["ticket_id"]: t for t in triage if "ticket_id" in t}
    reports = []
    for rep in replies:
        tid = rep.get("ticket_id")
        draft_data = rep.get("draft")
        if not tid or not draft_data:
            continue
        ticket = triage_by_id.get(tid)
        if not ticket or "error" in ticket:
            continue
        ctx = (kb_snippets or {}).get(tid, "")
        try:
            verdict, meta = judge_reply(ticket, draft_data, ctx)
            reports.append(
                {
                    "ticket_id": tid,
                    "overall_score": verdict.overall_score,
                    "criteria": [c.model_dump() for c in verdict.criteria],
                    "rewrite_hint": verdict.rewrite_hint,
                    **meta,
                }
            )
        except Exception as e:
            reports.append({"ticket_id": tid, "error": str(e)})

    summary = {
        "count": len(reports),
        "mean_score": round(
            sum(r["overall_score"] for r in reports if "overall_score" in r)
            / max(1, sum(1 for r in reports if "overall_score" in r)),
            3,
        ),
        "pass_rate_07": round(
            sum(1 for r in reports if r.get("overall_score", 0) >= 0.7)
            / max(1, len(reports)),
            3,
        ),
        "reports": reports,
    }
    ensure_dirs()
    JUDGE_REPORT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
