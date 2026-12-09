"""Configuration for the AC-RAG pipeline (paper Section 5.3, Table 2)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ACRAGConfig:
    # --- models -----------------------------------------------------------
    llm: str = "meta-llama/Llama-3.1-8B-Instruct"
    draft_llm: str | None = None  # defaults to `llm`
    embedder: str = "BAAI/bge-m3"
    load_in_4bit: bool = True
    dtype: str = "float16"

    # --- routing ----------------------------------------------------------
    tau_high: float = 0.35
    tau_low: float = 0.85
    tiers: tuple[int, ...] = (0, 3, 8)
    probe_tokens: int = 32
    entropy_norm_vocab: int = 32

    # --- retrieval --------------------------------------------------------
    alpha: float = 0.60  # dense weight; sparse weight is 1 - alpha
    chunk_words: int = 512
    chunk_overlap: int = 64
    index_path: str = "data/index.faiss"
    corpus_path: str = "data/corpus.jsonl"

    # --- generation -------------------------------------------------------
    max_new_tokens: int = 256
    temperature: float = 0.0
    system_prompt: str = (
        "You are a careful Indian legal assistant. Answer only from the numbered "
        "passages. Cite each claim as [Doc i]. If the passages do not answer the "
        "question, say so."
    )

    # --- evaluation -------------------------------------------------------
    metrics: tuple[str, ...] = ("f1", "rouge_l", "faithfulness", "latency")
    seed: int = 13
    extra: dict = field(default_factory=dict)

    def tier_for(self, entropy: float) -> int:
        """Return the retrieval depth k for a normalized draft entropy."""
        if entropy < self.tau_high:
            return self.tiers[0]
        if entropy <= self.tau_low:
            return self.tiers[1]
        return self.tiers[2]
