"""Hybrid dense + sparse retrieval over BGE-M3 with FAISS (paper Section 4.2).

Dense: BGE-M3 sentence embeddings, cosine similarity, FAISS inner-product index.
Sparse: BM25 lexical model (exact statutory wording, section numbers, citations).
Fusion: score = alpha * dense_norm + (1 - alpha) * sparse_norm, with both
components min-max normalized per query so alpha has a stable meaning.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Passage:
    id: int
    text: str
    source: str = ""
    year: int | None = None

    @property
    def label(self) -> str:
        return f"[Doc {self.id}] {self.source} {self.year or ''}".strip()


@dataclass
class Hit:
    passage: Passage
    dense: float
    sparse: float
    score: float


def chunk_text(text: str, words: int = 512, overlap: int = 64) -> list[str]:
    """Split into overlapping word windows (Table 2: 512 / 64)."""
    if overlap >= words:
        raise ValueError("overlap must be smaller than the window size")
    toks = text.split()
    step = words - overlap
    return [" ".join(toks[i : i + words]) for i in range(0, max(len(toks) - overlap, 1), step) if toks[i : i + words]]


class BM25:
    """Small in-memory BM25. Nothing to train, exact-match friendly."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [self._tf(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = (sum(self.lens) / len(self.lens)) if self.lens else 1.0

    @staticmethod
    def _tf(tokens: Sequence[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in tokens:
            out[t] = out.get(t, 0) + 1
        return out

    def idf(self, term: str) -> float:
        df = sum(1 for tf in self.tfs if term in tf)
        n = len(self.tfs)
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def scores(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        out: list[float] = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if not f:
                    continue
                s += self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg_len))
            out.append(s)
        return out


def _minmax(values: list[float]) -> list[float]:
    lo, hi = min(values, default=0.0), max(values, default=0.0)
    if hi - lo < 1e-9:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


class HybridRetriever:
    """Dense BGE-M3 + BM25 hybrid retriever.

    `faiss` and `sentence_transformers` load lazily, so the lexical half works
    without a GPU or model download.
    """

    def __init__(
        self,
        passages: Sequence[Passage],
        model_name: str = "BAAI/bge-m3",
        alpha: float = 0.60,
        index_path: str | None = None,
        device: str | None = None,
    ) -> None:
        self.passages = list(passages)
        self.alpha = alpha
        self.model_name = model_name
        self.index_path = index_path
        self.device = device
        self.bm25 = BM25([p.text for p in self.passages])
        self._model = None
        self._index = None

    # ------------------------------------------------------------------ build
    def build_index(self) -> None:
        faiss, np, model = self._deps()
        emb = model.encode(
            [p.text for p in self.passages],
            normalize_embeddings=True,
            batch_size=16,
            show_progress_bar=True,
        )
        arr = np.asarray(emb, dtype="float32")
        index = faiss.IndexFlatIP(arr.shape[1])
        index.add(arr)
        self._index = index
        if self.index_path:
            Path(self.index_path).parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, self.index_path)

    def _deps(self):
        try:
            import faiss
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional stack
            raise RuntimeError(
                "hybrid retrieval needs faiss-cpu, numpy and sentence-transformers; "
                "install with `pip install -r requirements.txt`"
            ) from exc
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return faiss, np, self._model

    def _dense_scores(self, query: str) -> list[float]:
        faiss, _, model = self._deps()
        if self._index is None:
            if not self.index_path or not Path(self.index_path).exists():
                self.build_index()
            else:
                self._index = faiss.read_index(self.index_path)
        qv = model.encode([query], normalize_embeddings=True)
        scores, idx = self._index.search(qv.astype("float32"), len(self.passages))
        dense = [0.0] * len(self.passages)
        for sc, i in zip(scores[0], idx[0]):
            if 0 <= i < len(dense):
                dense[int(i)] = float(sc)
        return dense

    # ------------------------------------------------------------------ query
    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        if top_k <= 0 or not self.passages:
            return []
        sparse = self.bm25.scores(query)
        try:
            dense = self._dense_scores(query)
        except RuntimeError:
            dense = [0.0] * len(self.passages)
        dn, sn = _minmax(dense), _minmax(sparse)
        hits = [
            Hit(p, dn[i], sn[i], self.alpha * dn[i] + (1 - self.alpha) * sn[i])
            for i, p in enumerate(self.passages)
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def search_many(self, queries: Sequence[str], top_k: int = 8) -> list[Hit]:
        """Merge sub-query result lists, keeping each passage's best score."""
        best: dict[int, Hit] = {}
        for q in queries:
            for h in self.search(q, top_k=top_k):
                prev = best.get(h.passage.id)
                if prev is None or h.score > prev.score:
                    best[h.passage.id] = h
        return sorted(best.values(), key=lambda h: h.score, reverse=True)[:top_k]

    # -------------------------------------------------------------- persistence
    @classmethod
    def from_jsonl(cls, path: str | Path, **kwargs) -> "HybridRetriever":
        passages: list[Passage] = []
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                passages.append(
                    Passage(
                        id=int(row.get("id", i + 1)),
                        text=row.get("text", ""),
                        source=row.get("source", ""),
                        year=row.get("year"),
                    )
                )
        return cls(passages, **kwargs)
