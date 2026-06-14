"""Общие пути проекта DeskPilot / CloudHost."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
KB_DIR = INPUT_DIR / "kb"
TICKETS_DIR = INPUT_DIR / "tickets"
PERSONAS_PATH = INPUT_DIR / "personas.json"
EVAL_GOLD_PATH = INPUT_DIR / "eval_gold.json"
CHROMA_DIR = INPUT_DIR / "chroma_db"

TRIAGE_PATH = OUTPUT_DIR / "triage.json"
REPLIES_PATH = OUTPUT_DIR / "replies.json"
JUDGE_REPORT_PATH = OUTPUT_DIR / "judge_report.json"
HALLUCINATION_REPORT_PATH = OUTPUT_DIR / "hallucination_report.json"
EVAL_RESULTS_PATH = OUTPUT_DIR / "eval_results.json"
RAG_EVAL_PATH = OUTPUT_DIR / "rag_eval.json"
TRACE_PATH = OUTPUT_DIR / "trace.jsonl"


def ensure_dirs() -> None:
    for d in (INPUT_DIR, OUTPUT_DIR, KB_DIR, TICKETS_DIR, CHROMA_DIR):
        d.mkdir(parents=True, exist_ok=True)


def list_kb_ids() -> list[str]:
    return sorted(p.stem for p in KB_DIR.glob("kb_*.md"))
