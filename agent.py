"""ReAct-агент DeskPilot с инструментами и trace."""

from __future__ import annotations

import datetime
import json
import time
import uuid
from json.decoder import JSONDecodeError
from pathlib import Path
from typing import Any

from llm_client import estimate_cost, get_model, make_raw_client
from paths import TRACE_PATH, ensure_dirs
from prompts import AGENT_SYSTEM
from schema import DraftReply
from tools import TOOL_SCHEMAS, TOOLS_IMPL, set_triage_cache


def _trace_ts() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _append_trace(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _exec_tool(name: str, args: dict) -> dict:
    fn = TOOLS_IMPL.get(name)
    if fn is None:
        return {"error": f"unknown tool: {name}"}
    try:
        return fn(**args)
    except TypeError as e:
        return {"error": f"bad args for {name}: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def run_reply_agent(
    ticket_id: str,
    *,
    max_steps: int = 8,
    trace_path: Path | None = None,
    run_id: str | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Agent loop для одного тикета. Финал — draft_reply."""
    client = make_raw_client()
    model = get_model()
    run_id = run_id or str(uuid.uuid4())
    trace_path = trace_path or TRACE_PATH
    ensure_dirs()
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    user_msg = (
        f"Обработай тикет {ticket_id}. "
        "Сначала get_ticket, затем search_kb. Финал — draft_reply с kb_ids из поиска."
    )
    messages: list[dict] = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": user_msg},
    ]

    trace: list[dict] = []
    tools_used: list[str] = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    t0 = time.time()
    draft: DraftReply | None = None

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.0,
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        u = getattr(resp, "usage", None)
        if u:
            usage_total["prompt_tokens"] += u.prompt_tokens
            usage_total["completion_tokens"] += u.completion_tokens
            usage_total["cost_usd"] += estimate_cost(u.prompt_tokens, u.completion_tokens)

        if verbose:
            names = [tc.function.name for tc in (msg.tool_calls or [])]
            print(f"  [{ticket_id}] step {step}: {names or 'text'}")

        if not msg.tool_calls:
            break

        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except JSONDecodeError as e:
                obs = {"error": f"bad JSON args: {e}"}
                args = {}
            else:
                obs = _exec_tool(tc.function.name, args)
                if tc.function.name not in tools_used:
                    tools_used.append(tc.function.name)

            if tc.function.name == "draft_reply" and "error" not in obs:
                try:
                    draft = DraftReply.model_validate(obs)
                except Exception:
                    pass

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(obs, ensure_ascii=False),
                }
            )
            event = {
                "run_id": run_id,
                "ticket_id": ticket_id,
                "ts": _trace_ts(),
                "step": step,
                "call": tc.function.name,
                "args": args,
                "obs": obs if isinstance(obs, dict) else str(obs)[:500],
            }
            trace.append(event)
            _append_trace(trace_path, event)

        if draft is not None:
            break

    latency = round(time.time() - t0, 2)
    usage_total["cost_usd"] = round(usage_total["cost_usd"], 6)

    return {
        "ticket_id": ticket_id,
        "run_id": run_id,
        "draft": draft.model_dump() if draft else None,
        "steps": step,
        "tools_used": tools_used,
        "trace": trace,
        "usage": usage_total,
        "latency_sec": latency,
        "error": None if draft else "no draft_reply produced",
    }


def run_batch(
    ticket_ids: list[str],
    triage: list[dict],
    *,
    max_steps: int = 8,
    verbose: bool = False,
) -> list[dict]:
    set_triage_cache(triage)
    if TRACE_PATH.exists():
        TRACE_PATH.unlink()
    results = []
    for tid in ticket_ids:
        if verbose:
            print(f"Agent: {tid}")
        results.append(run_reply_agent(tid, max_steps=max_steps, verbose=verbose))
    return results
