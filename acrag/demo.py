"""Minimal CLI: one query, end to end, with the routing trace printed.

    python -m acrag.demo --corpus data/corpus.jsonl --query "Which article covers writs?"
"""

from __future__ import annotations

import argparse
import json

from .config import ACRAGConfig
from .pipeline import ACRAG
from .retriever import HybridRetriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    ap.add_argument("--query", required=True)
    ap.add_argument("--tau-high", type=float, default=0.35)
    ap.add_argument("--tau-low", type=float, default=0.85)
    args = ap.parse_args()

    pipe = ACRAG(HybridRetriever.from_jsonl(args.corpus), ACRAGConfig(tau_high=args.tau_high, tau_low=args.tau_low))
    res = pipe.answer(args.query)
    print(json.dumps(
        {
            "query": res.query,
            "entropy": round(res.entropy, 3),
            "k": res.k,
            "sub_queries": res.sub_queries,
            "citations": res.citations,
            "answer": res.answer,
            "latency_s": round(res.latency_s, 3),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
