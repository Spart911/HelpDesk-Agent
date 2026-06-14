"""Hybrid RAG (BM25 + dense + RRF) для KB CloudHost."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

from llm_client import get_embed_model
from paths import CHROMA_DIR, KB_DIR, OUTPUT_DIR, RAG_EVAL_PATH, ensure_dirs

STRATEGIES = ("fixed", "recursive")
RECURSIVE_SEPARATORS = ["\n### ", "\n## ", "\n\n", "\n", ". ", "? ", "! ", " "]

_chroma: chromadb.PersistentClient | None = None
_embed_fn = None
_collections: dict = {}
_bm25_cache: dict[str, tuple] = {}


def tokenize_ru(text: str) -> list[str]:
    return re.findall(r"[а-яa-z0-9ё-]{2,}", text.lower())


def chunk_text_fixed(text: str, chunk_size: int = 2000) -> list[str]:
    return [
        text[i : i + chunk_size]
        for i in range(0, len(text), chunk_size)
        if text[i : i + chunk_size].strip()
    ]


def chunk_text_recursive(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = -1
            for sep in RECURSIVE_SEPARATORS:
                pos = window.rfind(sep)
                if pos > chunk_size // 3:
                    cut = pos + len(sep)
                    break
            if cut > 0:
                end = start + cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(text: str, strategy: str) -> list[str]:
    if strategy == "fixed":
        return chunk_text_fixed(text)
    if strategy == "recursive":
        return chunk_text_recursive(text)
    raise ValueError(f"Unknown strategy: {strategy}")


def bm25_cache_path(strategy: str) -> Path:
    return KB_DIR.parent / f"bm25_cache_{strategy}.json"


def _embedder():
    global _embed_fn
    if _embed_fn is None:
        _embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=get_embed_model()
        )
    return _embed_fn


def _client() -> chromadb.PersistentClient:
    global _chroma
    if _chroma is None:
        ensure_dirs()
        _chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _chroma


def collection_name(strategy: str) -> str:
    return f"cloudhost_{strategy}"


def get_collection(strategy: str = "recursive"):
    if strategy not in _collections:
        _collections[strategy] = _client().get_or_create_collection(
            name=collection_name(strategy),
            embedding_function=_embedder(),
            metadata={"hnsw:space": "cosine"},
        )
    return _collections[strategy]


def corpus_files() -> list[Path]:
    files = sorted(KB_DIR.glob("kb_*.md"))
    if not files:
        raise FileNotFoundError(f"KB not found in {KB_DIR}. Run: python generate_data.py")
    return files


def ingest(strategy: str = "recursive") -> int:
    col = get_collection(strategy)
    existing = col.get()
    if existing["ids"]:
        col.delete(ids=existing["ids"])

    all_chunks: list[str] = []
    all_ids: list[str] = []
    all_meta: list[dict] = []

    for path in corpus_files():
        text = path.read_text(encoding="utf-8")
        kb_id = path.stem
        for i, chunk in enumerate(chunk_document(text, strategy)):
            all_chunks.append(chunk)
            all_ids.append(f"{kb_id}__{i}")
            all_meta.append({"kb_id": kb_id, "chunk_id": i, "strategy": strategy})

    col.add(documents=all_chunks, ids=all_ids, metadatas=all_meta)
    cache = {
        "strategy": strategy,
        "ids": all_ids,
        "tokens": [tokenize_ru(c) for c in all_chunks],
        "texts": all_chunks,
        "kb_ids": [m["kb_id"] for m in all_meta],
    }
    bm25_cache_path(strategy).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    _bm25_cache.pop(strategy, None)
    return col.count()


def _load_bm25(strategy: str) -> tuple[BM25Okapi, list[str], list[str], list[str]]:
    if strategy in _bm25_cache:
        return _bm25_cache[strategy]
    path = bm25_cache_path(strategy)
    if not path.exists():
        ingest(strategy)
        path = bm25_cache_path(strategy)
    data = json.loads(path.read_text(encoding="utf-8"))
    tup = (BM25Okapi(data["tokens"]), data["ids"], data["texts"], data.get("kb_ids", []))
    _bm25_cache[strategy] = tup
    return tup


def retrieve_dense(query: str, k: int = 5, strategy: str = "recursive") -> dict:
    col = get_collection(strategy)
    if col.count() == 0:
        ingest(strategy)
    return col.query(query_texts=[query], n_results=k)


def hybrid_retrieve(
    query: str,
    k: int = 5,
    top: int = 15,
    c: int = 60,
    strategy: str = "recursive",
) -> dict:
    col = get_collection(strategy)
    if col.count() == 0:
        ingest(strategy)

    dense = col.query(query_texts=[query], n_results=top)
    dense_ids = dense["ids"][0]

    bm25, bm25_ids, bm25_texts, kb_ids = _load_bm25(strategy)
    scores = bm25.get_scores(tokenize_ru(query))
    bm25_order = sorted(range(len(bm25_ids)), key=lambda i: scores[i], reverse=True)[:top]
    sparse_ids = [bm25_ids[i] for i in bm25_order]

    rrf: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (c + rank + 1)
    for rank, cid in enumerate(sparse_ids):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (c + rank + 1)

    ordered = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:k]
    top_ids = [cid for cid, _ in ordered]

    text_by_id = dict(zip(bm25_ids, bm25_texts))
    kb_by_id = dict(zip(bm25_ids, kb_ids))
    for i, did in enumerate(dense["ids"][0]):
        text_by_id[did] = dense["documents"][0][i]
        if dense["metadatas"] and dense["metadatas"][0]:
            kb_by_id[did] = dense["metadatas"][0][i].get("kb_id", did.split("__")[0])

    return {
        "ids": [top_ids],
        "documents": [[text_by_id[i] for i in top_ids]],
        "kb_ids": [[kb_by_id.get(i, i.split("__")[0]) for i in top_ids]],
        "scores": [[rrf[i] for i in top_ids]],
    }


def search_kb(query: str, top_k: int = 5, strategy: str = "recursive") -> list[dict]:
    hits = hybrid_retrieve(query, k=top_k, strategy=strategy)
    results = []
    for cid, doc, kb_id, score in zip(
        hits["ids"][0],
        hits["documents"][0],
        hits["kb_ids"][0],
        hits["scores"][0],
    ):
        results.append(
            {
                "chunk_id": cid,
                "kb_id": kb_id,
                "text": doc,
                "score": round(float(score), 4),
            }
        )
    return results


def get_kb_article(kb_id: str) -> dict:
    path = KB_DIR / f"{kb_id}.md"
    if not path.exists():
        return {"error": f"article not found: {kb_id}"}
    return {"kb_id": kb_id, "text": path.read_text(encoding="utf-8")}


RAG_GOLD_QUESTIONS = [
    {"id": 1, "question": "Срок полного возврата на тарифе Starter?", "gold_kb": ["kb_01_refund_policy"]},
    {"id": 2, "question": "Какие NS для делегирования домена?", "gold_kb": ["kb_02_dns_setup"]},
    {"id": 3, "question": "SLA uptime для Pro?", "gold_kb": ["kb_03_sla_uptime"]},
    {"id": 4, "question": "Сколько ждать provisioning VPS Starter?", "gold_kb": ["kb_04_vps_provisioning"]},
    {"id": 5, "question": "Grace period при просрочке оплаты?", "gold_kb": ["kb_05_billing_invoices"]},
    {"id": 6, "question": "Блокировка панели после неудачных входов?", "gold_kb": ["kb_06_password_reset_access"]},
    {"id": 7, "question": "Лимит сертификатов Let's Encrypt в неделю?", "gold_kb": ["kb_07_ssl_certificates"]},
    {"id": 8, "question": "Когда эскалировать на L2?", "gold_kb": ["kb_08_incident_playbook"]},
    {"id": 9, "question": "Срок хранения бэкапов Pro?", "gold_kb": ["kb_09_backup_restore"]},
    {"id": 10, "question": "Anti-DDoS лимит на Business?", "gold_kb": ["kb_10_network_firewall"]},
]


def eval_rag(k: int = 5, strategy: str = "recursive") -> dict:
    results = []
    total = 0.0
    for item in RAG_GOLD_QUESTIONS:
        hits = hybrid_retrieve(item["question"], k=k, strategy=strategy)
        found_kb = set(hits["kb_ids"][0])
        score = sum(1 for g in item["gold_kb"] if g in found_kb) / len(item["gold_kb"])
        total += score
        results.append({**item, "hit": score, "retrieved_kb": list(found_kb)})
    summary = {
        "strategy": strategy,
        "k": k,
        "hit_rate_at_k": round(total / len(RAG_GOLD_QUESTIONS), 3),
        "results": results,
    }
    ensure_dirs()
    OUTPUT_DIR.mkdir(exist_ok=True)
    RAG_EVAL_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ingest", "eval"])
    ap.add_argument("--strategy", default="recursive", choices=STRATEGIES)
    args = ap.parse_args()
    t0 = time.time()
    if args.cmd == "ingest":
        n = ingest(args.strategy)
        print(f"Ingested {n} chunks [{args.strategy}] in {time.time()-t0:.1f}s")
    else:
        s = eval_rag(strategy=args.strategy)
        print(f"hit-rate@5 = {s['hit_rate_at_k']}")
