"""IE / triage batch для тикетов CloudHost."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from llm_client import estimate_cost, get_model, make_client
from paths import REPLIES_PATH, TICKETS_DIR, TRIAGE_PATH, ensure_dirs
from prompts import IE_SYSTEM
from schema import Ticket


def load_ticket_text(ticket_id: str) -> str:
    path = TICKETS_DIR / f"{ticket_id}.txt"
    if not path.exists():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8")


def load_persona_map() -> dict[str, str]:
    personas_path = Path(__file__).parent / "input" / "personas.json"
    if not personas_path.exists():
        return {}
    personas = json.loads(personas_path.read_text(encoding="utf-8"))
    return {p["id"]: p for p in personas}


def extract_ticket(ticket_id: str, ticket_text: str, persona_id: str | None = None) -> tuple[Ticket, dict]:
    client = make_client()
    model = get_model()
    t0 = time.time()
    ticket, resp = client.chat.completions.create(
        model=model,
        response_model=Ticket,
        max_retries=3,
        temperature=0.0,
        with_completion=True,
        messages=[
            {"role": "system", "content": IE_SYSTEM},
            {
                "role": "user",
                "content": f"ticket_id={ticket_id}\n\nТекст тикета:\n{ticket_text}",
            },
        ],
    )
    ticket.ticket_id = ticket_id
    if persona_id:
        ticket.persona_id = persona_id
    ticket.customer_quotes = [q for q in ticket.customer_quotes if q and q in ticket_text][:3]

    u = getattr(resp, "usage", None)
    meta = {
        "latency_sec": round(time.time() - t0, 2),
        "prompt_tokens": u.prompt_tokens if u else 0,
        "completion_tokens": u.completion_tokens if u else 0,
        "cost_usd": estimate_cost(u.prompt_tokens, u.completion_tokens) if u else 0.0,
    }
    return ticket, meta


def list_ticket_ids(limit: int | None = None) -> list[str]:
    ids = sorted(p.stem for p in TICKETS_DIR.glob("ticket_*.txt"))
    if limit:
        return ids[:limit]
    return ids


def run_triage(ticket_ids: list[str] | None = None, verbose: bool = True) -> list[dict]:
    ensure_dirs()
    ids = ticket_ids or list_ticket_ids()
    results: list[dict] = []
    for tid in ids:
        text = load_ticket_text(tid)
        if verbose:
            print(f"Triage: {tid}")
        try:
            ticket, meta = extract_ticket(tid, text)
            row = ticket.model_dump()
            row.update(meta)
            results.append(row)
        except Exception as e:
            results.append({"ticket_id": tid, "error": str(e)})
    TRIAGE_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def run_all(limit: int | None = None, max_steps: int = 8, verbose: bool = True) -> None:
    from agent import run_batch
    from hallucination import run_hallucination_report
    from judge import judge_batch
    from rag import eval_rag, ingest

    ensure_dirs()
    t0 = time.time()

    if verbose:
        print("=== RAG ingest ===")
    ingest("recursive")
    rag_stats = eval_rag()
    if verbose:
        print(f"RAG hit-rate@5: {rag_stats['hit_rate_at_k']}")

    ids = list_ticket_ids(limit)
    if verbose:
        print(f"=== Triage ({len(ids)} tickets) ===")
    triage = run_triage(ids, verbose=verbose)

    if verbose:
        print("=== Agent ===")
    replies = run_batch(ids, triage, max_steps=max_steps, verbose=verbose)
    REPLIES_PATH.write_text(json.dumps(replies, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print("=== Judge ===")
    judge_batch(triage, replies, {})

    if verbose:
        print("=== Hallucination check ===")
    hall = run_hallucination_report(replies)
    if verbose:
        print(f"Ghost rate: {hall['ghost_rate_pct']}%")

    elapsed = round((time.time() - t0) / 60, 1)
    if verbose:
        print(f"\nDone in ~{elapsed} min. Artifacts in output/")


def main() -> None:
    ap = argparse.ArgumentParser(description="DeskPilot IE / full pipeline")
    ap.add_argument("--all", action="store_true", help="полный прогон (triage+agent+judge)")
    ap.add_argument("--triage", action="store_true", help="только triage")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--max-steps", type=int, default=8)
    args = ap.parse_args()

    if args.all:
        run_all(limit=args.limit, max_steps=args.max_steps)
        return

    if args.ids:
        ids = args.ids
    elif args.limit:
        ids = list_ticket_ids(args.limit)
    else:
        ids = list_ticket_ids(5)

    run_triage(ids)


if __name__ == "__main__":
    main()
