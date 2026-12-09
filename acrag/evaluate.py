"""Benchmark AC-RAG against Zero-Shot, Static Hybrid RAG (k=5) and FLARE-style retrieval.

Usage:
    python -m acrag.evaluate --corpus data/corpus.jsonl --queries data/indiclegalqa_sample.jsonl
    python -m acrag.evaluate --mock      # no GPU, no downloads, checks the wiring
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import ACRAGConfig
from .metrics import citation_faithfulness, evaluate_rows, rouge_l, token_f1
from .pipeline import ACRAG
from .retriever import HybridRetriever, Passage


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def static_rag(pipe: ACRAG, query: str, k: int = 5) -> dict:
    hits = pipe.retriever.search(query, top_k=k)
    answer = pipe.generate(query, hits)
    return {"answer": answer, "k": k, "latency_s": 0.0, "context": [(h.passage.id, h.passage.text) for h in hits]}


def zero_shot(pipe: ACRAG, query: str) -> dict:
    answer = pipe.generate(query, [])
    return {"answer": answer, "k": 0, "latency_s": 0.0, "context": []}


def flare_like(pipe: ACRAG, query: str, threshold: float = 0.6) -> dict:
    """One confidence check at sentence 1, then retrieve once - FLARE's idea, simplified."""
    hits = pipe.retriever.search(query, top_k=5)
    answer = pipe.generate(query, hits)
    if citation_faithfulness(answer, [(h.passage.id, h.passage.text) for h in hits]) < threshold:
        hits = pipe.retriever.search_many([query, query + " statutory provision"], top_k=5)
        answer = pipe.generate(query, hits)
    return {"answer": answer, "k": 5, "latency_s": 0.0, "context": [(h.passage.id, h.passage.text) for h in hits]}


def benchmark(pipe: ACRAG, queries: list[dict]) -> dict:
    systems = {
        "zero_shot": zero_shot,
        "static_hybrid_k5": static_rag,
        "flare": flare_like,
        "ac_rag": lambda p, q: (lambda r: {"answer": r.answer, "k": r.k, "latency_s": r.latency_s,
                                           "context": [(h.passage.id, h.passage.text) for h in r.context]})(p.answer(q)),
    }
    out: dict[str, dict] = {}
    for name, fn in systems.items():
        rows = []
        for item in queries:
            t0 = time.perf_counter()
            res = fn(pipe, item["question"])
            elapsed = res.get("latency_s") or (time.perf_counter() - t0)
            rows.append(
                {
                    "answer": res["answer"],
                    "prediction": res["answer"],
                    "reference": item["answer"],
                    "context": res["context"],
                    "latency_s": elapsed,
                    "k": res["k"],
                }
            )
        agg = evaluate_rows(rows)
        agg["avg_k"] = sum(r["k"] for r in rows) / (len(rows) or 1)
        out[name] = agg
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="AC-RAG benchmark")
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    ap.add_argument("--queries", default="data/indiclegalqa_sample.jsonl")
    ap.add_argument("--tau-high", type=float, default=0.35)
    ap.add_argument("--tau-low", type=float, default=0.85)
    ap.add_argument("--alpha", type=float, default=0.60)
    ap.add_argument("--mock", action="store_true", help="skip model loading; check the metric wiring only")
    args = ap.parse_args()

    cfg = ACRAGConfig(tau_high=args.tau_high, tau_low=args.tau_low, alpha=args.alpha)

    if args.mock:
        pred = "Article 124 establishes the Supreme Court. [Doc 1]"
        ref = "Article 124 establishes the Supreme Court of India."
        print(json.dumps({"f1": round(token_f1(pred, ref), 4),
                          "rouge_l": round(rouge_l(pred, ref), 4),
                          "faithfulness": round(citation_faithfulness(pred, [(1, ref)]), 4)}, indent=2))
        return

    if not Path(args.corpus).exists():
        raise SystemExit(f"corpus not found: {args.corpus}")
    retriever = HybridRetriever.from_jsonl(args.corpus, alpha=cfg.alpha)
    pipe = ACRAG(retriever, cfg)
    queries = load_jsonl(args.queries)
    print(json.dumps(benchmark(pipe, queries), indent=2))


if __name__ == "__main__":
    main()
