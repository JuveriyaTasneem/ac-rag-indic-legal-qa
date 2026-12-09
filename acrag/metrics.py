"""Evaluation metrics (paper Section 5.4): Token-F1, ROUGE-L, citation faithfulness."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

from .retriever import tokenize

CITE_RE = re.compile(r"\[Doc\s*\d+\]")

STOP = set(
    "a an the of to in on for and or is are was were be been being by with under as at from that this it "
    "its any all such not no if can may shall which what how does do when who whom whose than then there "
    "their his her he she they them we our you your".split()
)


def _content(text: str) -> list[str]:
    return [t for t in tokenize(CITE_RE.sub(" ", text)) if t not in STOP]


def token_f1(prediction: str, reference: str) -> float:
    """Harmonic mean of token precision and recall against a reference answer."""
    p, g = Counter(_content(prediction)), Counter(_content(reference))
    if not p or not g:
        return 0.0
    common = sum((p & g).values())
    if not common:
        return 0.0
    precision = common / sum(p.values())
    recall = common / sum(g.values())
    return 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, reference: str) -> float:
    """LCS-based F1 (longest common subsequence) over content tokens."""
    a, b = _content(prediction), _content(reference)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            cur[j] = prev[j - 1] + 1 if a[i - 1] == b[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.0
    precision, recall = lcs / len(a), lcs / len(b)
    return 2 * precision * recall / (precision + recall)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if len(s.strip()) > 20]


def citation_faithfulness(answer: str, passages: Iterable[str | tuple[int, str]]) -> float:
    """Share of answer sentences supported by a cited passage.

    A sentence is grounded when at least 60% of its content tokens appear in the
    passages it cites (or in any provided passage when it carries no marker).
    """
    ctx_by_doc: dict[int, set[str]] = {}
    for item in passages:
        if isinstance(item, tuple):
            doc_id, text = item
            ctx_by_doc[doc_id] = set(_content(text))
        else:
            ctx_by_doc[-1] = ctx_by_doc.get(-1, set()) | set(_content(item))
    all_ctx = set().union(*ctx_by_doc.values()) if ctx_by_doc else set()

    sentences = split_sentences(answer) or ([answer.strip()] if answer.strip() else [])
    if not sentences:
        return 0.0
    grounded = 0
    for sent in sentences:
        marks = [int(m) for m in re.findall(r"\[Doc (\d+)\]", sent)]
        ctx = set().union(*[ctx_by_doc.get(m, set()) for m in marks]) if marks else all_ctx
        toks = _content(sent)
        if toks and sum(1 for t in toks if t in ctx) / len(toks) >= 0.6:
            grounded += 1
    return grounded / len(sentences)


def evaluate_rows(results: list[dict]) -> dict:
    """Aggregate a list of {prediction, reference, answer, context} rows."""
    n = len(results) or 1
    return {
        "f1": sum(token_f1(r["prediction"], r["reference"]) for r in results) / n,
        "rouge_l": sum(rouge_l(r["prediction"], r["reference"]) for r in results) / n,
        "faithfulness": sum(citation_faithfulness(r["answer"], r.get("context", [])) for r in results) / n,
        "latency_s": sum(r.get("latency_s", 0.0) for r in results) / n,
        "n": len(results),
    }
