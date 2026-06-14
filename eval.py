"""Eval DeskPilot: правильность + path metrics, baseline ablation."""

from __future__ import annotations

import argparse
import json
import time

from agent import run_reply_agent
from hallucination import check_reply, run_hallucination_report
from judge import judge_reply
from llm_client import estimate_cost, get_model, make_client
from paths import (
    EVAL_GOLD_PATH,
    EVAL_RESULTS_PATH,
    REPLIES_PATH,
    TICKETS_DIR,
    TRIAGE_PATH,
    ensure_dirs,
)
from pipeline import extract_ticket, load_ticket_text, run_triage
from prompts import BASELINE_REPLY_SYSTEM
from rag import eval_rag, ingest, search_kb
from schema import DraftReply

from tools import set_triage_cache


def load_gold() -> list[dict]:
    return json.loads(EVAL_GOLD_PATH.read_text(encoding="utf-8"))


def load_triage() -> list[dict]:
    if not TRIAGE_PATH.exists():
        return run_triage(load_gold_ids(), verbose=False)
    return json.loads(TRIAGE_PATH.read_text(encoding="utf-8"))


def load_gold_ids() -> list[str]:
    return [g["id"] for g in load_gold()]


def severity_ok(gold: dict, predicted: dict) -> bool:
    gs = gold["severity"]
    ps = predicted.get("severity")
    if ps is None:
        return False
    return ps == gs or abs(ps - gs) <= 1


def check_gold_case(gold: dict, triage_row: dict, reply_row: dict, judge_row: dict | None) -> dict:
    draft = reply_row.get("draft") or {}
    ticket_text = load_ticket_text(gold["id"])

    cite_ids = {c.get("kb_id") for c in draft.get("citations", [])}
    must_cite_ok = all(k in cite_ids for k in gold.get("must_cite_kb", []))

    reply_text = (draft.get("reply_text") or "").lower()
    must_have_ok = all(s.lower() in reply_text for s in gold.get("must_have_in_reply", []))
    must_not_ok = all(s.lower() not in reply_text for s in gold.get("must_not_have", []))

    cat_ok = triage_row.get("category") == gold["category"]
    sev_ok = severity_ok(gold, triage_row)

    hall = check_reply(draft, ticket_text) if draft else {"ghost_kb_count": 99}
    ghost_ok = hall.get("ghost_kb_count", 99) == 0

    judge_score = (judge_row or {}).get("overall_score", 0)
    judge_ok = judge_score >= 0.7

    ok = all([cat_ok, sev_ok, must_cite_ok, must_have_ok, must_not_ok, ghost_ok, judge_ok])

    return {
        "id": gold["id"],
        "ok": ok,
        "category_ok": cat_ok,
        "severity_ok": sev_ok,
        "must_cite_ok": must_cite_ok,
        "must_have_ok": must_have_ok,
        "must_not_ok": must_not_ok,
        "ghost_ok": ghost_ok,
        "judge_ok": judge_ok,
        "judge_score": judge_score,
        "steps": reply_row.get("steps", 0),
        "tools_used": reply_row.get("tools_used", []),
        "input_tokens": reply_row.get("usage", {}).get("prompt_tokens", 0),
        "output_tokens": reply_row.get("usage", {}).get("completion_tokens", 0),
        "cost_usd": reply_row.get("usage", {}).get("cost_usd", 0),
        "latency_sec": reply_row.get("latency_sec", 0),
        "mode": reply_row.get("mode", "agent"),
        "comment": gold.get("comment"),
    }


def baseline_reply(ticket_id: str, ticket_text: str, triage_row: dict) -> dict:
    """Ablation: один промпт без tools."""
    hits = search_kb(ticket_text[:500], top_k=5)
    ctx = "\n\n".join(f"[{h['kb_id']}]\n{h['text']}" for h in hits)
    client = make_client()
    t0 = time.time()
    draft, resp = client.chat.completions.create(
        model=get_model(),
        response_model=DraftReply,
        max_retries=3,
        temperature=0.2,
        with_completion=True,
        messages=[
            {"role": "system", "content": BASELINE_REPLY_SYSTEM},
            {
                "role": "user",
                "content": f"ticket_id={ticket_id}\ncategory={triage_row.get('category')}\n\n"
                f"Тикет:\n{ticket_text}\n\nKB:\n{ctx}",
            },
        ],
    )
    draft.ticket_id = ticket_id
    u = getattr(resp, "usage", None)
    return {
        "ticket_id": ticket_id,
        "draft": draft.model_dump(),
        "steps": 1,
        "tools_used": ["baseline_prompt"],
        "usage": {
            "prompt_tokens": u.prompt_tokens if u else 0,
            "completion_tokens": u.completion_tokens if u else 0,
            "cost_usd": estimate_cost(u.prompt_tokens, u.completion_tokens) if u else 0,
        },
        "latency_sec": round(time.time() - t0, 2),
        "mode": "baseline",
    }


def run_eval(
    *,
    full: bool = False,
    baseline: bool = False,
    verbose: bool = True,
) -> dict:
    ensure_dirs()
    ingest("recursive")

    gold = load_gold()
    ids = [g["id"] for g in gold]
    if full:
        all_ids = sorted(p.stem for p in TICKETS_DIR.glob("ticket_*.txt"))
    else:
        all_ids = ids

    triage = run_triage(all_ids if full else ids, verbose=verbose)
    triage_by_id = {t["ticket_id"]: t for t in triage if "ticket_id" in t}

    replies = []
    set_triage_cache(triage)
    for gid in ids:
        if verbose:
            print(f"Reply {'baseline' if baseline else 'agent'}: {gid}")
        if baseline:
            text = load_ticket_text(gid)
            rep = baseline_reply(gid, text, triage_by_id.get(gid, {}))
        else:
            rep = run_reply_agent(gid, verbose=False)
            rep["mode"] = "agent"
        replies.append(rep)

    REPLIES_PATH.write_text(json.dumps(replies, ensure_ascii=False, indent=2), encoding="utf-8")

    judge_reports = {}
    for rep in replies:
        tid = rep["ticket_id"]
        draft = rep.get("draft")
        tr = triage_by_id.get(tid)
        if not draft or not tr:
            continue
        hits = search_kb(load_ticket_text(tid)[:400], top_k=3)
        ctx = "\n".join(h["text"] for h in hits)
        try:
            verdict, _ = judge_reply(tr, draft, ctx)
            judge_reports[tid] = {"overall_score": verdict.overall_score}
        except Exception as e:
            judge_reports[tid] = {"overall_score": 0, "error": str(e)}

    replies_by_id = {r["ticket_id"]: r for r in replies}
    results = [
        check_gold_case(
            g,
            triage_by_id.get(g["id"], {}),
            replies_by_id.get(g["id"], {}),
            judge_reports.get(g["id"]),
        )
        for g in gold
    ]

    pass_rate = sum(1 for r in results if r["ok"]) / len(results)
    by_cat: dict[str, list] = {}
    for r in results:
        g = next(x for x in gold if x["id"] == r["id"])
        by_cat.setdefault(g["category"], []).append(r["ok"])

    summary = {
        "mode": "baseline" if baseline else "agent",
        "full_corpus": full,
        "gold_count": len(gold),
        "pass_rate_overall": round(pass_rate, 3),
        "pass_rate_by_category": {k: round(sum(v) / len(v), 3) for k, v in by_cat.items()},
        "mean_judge_score": round(
            sum(r["judge_score"] for r in results) / len(results), 3
        ),
        "mean_steps": round(sum(r["steps"] for r in results) / len(results), 2),
        "total_cost_usd": round(sum(r["cost_usd"] for r in results), 4),
        "results": results,
    }

    run_hallucination_report(replies)
    rag_summary = eval_rag()

    judge_full = {
        "count": len(judge_reports),
        "mean_score": round(
            sum(j.get("overall_score", 0) for j in judge_reports.values()) / max(1, len(judge_reports)),
            3,
        ),
        "reports": [{"ticket_id": k, **v} for k, v in judge_reports.items()],
    }
    from paths import JUDGE_REPORT_PATH

    JUDGE_REPORT_PATH.write_text(json.dumps(judge_full, ensure_ascii=False, indent=2), encoding="utf-8")

    summary["rag_hit_rate_at_5"] = rag_summary["hit_rate_at_k"]
    out_path = (
        EVAL_RESULTS_PATH.with_name("eval_results_baseline.json")
        if baseline
        else EVAL_RESULTS_PATH
    )
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print(f"\nPass rate: {summary['pass_rate_overall']:.1%}")
        print(f"Mean judge: {summary['mean_judge_score']}")
        print(f"RAG hit@5: {summary['rag_hit_rate_at_5']}")

    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    args = ap.parse_args()
    run_eval(full=args.full, baseline=args.baseline)


if __name__ == "__main__":
    main()
