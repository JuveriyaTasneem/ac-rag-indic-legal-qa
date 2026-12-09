"""AC-RAG inference pipeline (Algorithm 1, paper Section 4.3).

    draft, probs <- M.generate_with_scores(q, max_tokens=32)
    entropy      <- NormalizedEntropy(probs)
    if entropy < tau_high:      k = 0; answer = draft
    elif entropy <= tau_low:    k = 3; answer = M.generate(q, hybrid_search(q, 3))
    else:                       k = 8; answer = M.generate(q, hybrid_search(decompose(q), 8))
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .config import ACRAGConfig
from .entropy import length_normalized_entropy
from .retriever import Hit, HybridRetriever


@dataclass
class ACRAGResult:
    query: str
    answer: str
    entropy: float
    k: int
    context: list[Hit] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    trace: dict = field(default_factory=dict)

    @property
    def citations(self) -> list[int]:
        return sorted({int(m) for m in re.findall(r"\[Doc (\d+)\]", self.answer)})


class ACRAG:
    """AC-RAG: training-free, entropy-routed hybrid RAG."""

    def __init__(self, retriever: HybridRetriever, config: ACRAGConfig | None = None) -> None:
        self.retriever = retriever
        self.cfg = config or ACRAGConfig()
        self._model = None
        self._tokenizer = None

    # ------------------------------------------------------------------ models
    def _load_llm(self):
        if self._model is not None:
            return self._model, self._tokenizer
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        kwargs: dict = {"device_map": "auto", "torch_dtype": getattr(torch, self.cfg.dtype)}
        if self.cfg.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.llm)
        self._model = AutoModelForCausalLM.from_pretrained(self.cfg.llm, **kwargs)
        self._model.eval()
        return self._model, self._tokenizer

    def _chat(self, user: str) -> str:
        tok = self._tokenizer
        if getattr(tok, "chat_template", None):
            return tok.apply_chat_template(
                [{"role": "system", "content": self.cfg.system_prompt}, {"role": "user", "content": user}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"{self.cfg.system_prompt}\n\n{user}\n\nAnswer:"

    # -------------------------------------------------------------- draft probe
    def draft_probe(self, query: str) -> tuple[str, float, list]:
        """Greedy draft of <= probe_tokens, then length-normalized entropy."""
        import torch

        model, tok = self._load_llm()
        prompt = self._chat(query)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=self.cfg.probe_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tok.eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        scores = torch.stack(out.scores, dim=0)  # (L, vocab)
        entropy = length_normalized_entropy(scores, vocab_norm=self.cfg.entropy_norm_vocab)
        draft = tok.decode(out.sequences[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        return draft, entropy, scores

    # ------------------------------------------------------------- generation
    def generate(self, query: str, hits: list[Hit], draft: str | None = None) -> str:
        model, tok = self._load_llm()
        if hits:
            ctx = "\n\n".join(f"[Doc {h.passage.id}] {h.passage.text}" for h in hits)
            user = (
                f"Question: {query}\n\nPassages:\n{ctx}\n\n"
                "Answer in 2-4 sentences. Cite each claim as [Doc i]."
            )
        else:
            user = f"Question: {query}\n\nAnswer from general legal knowledge in 1-3 sentences."
        prompt = self._chat(user)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=self.cfg.temperature > 0,
                temperature=self.cfg.temperature or None,
                pad_token_id=tok.eos_token_id,
            )
        return tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def decompose(self, query: str, max_sub: int = 2) -> list[str]:
        """Split a multi-issue legal question into retrieval sub-queries.

        A trained decomposer is out of scope for a training-free pipeline, so the
        split is rule-based: conjunctions, semicolons and question-part boundaries.
        """
        text = query.strip().rstrip("?")
        parts = [p.strip() for p in re.split(r";|,\s*and\s+|\s+and\s+|\?\s*", text) if p and len(p.strip()) > 12]
        return parts[:max_sub] or [query]

    # ------------------------------------------------------------------ pipeline
    def answer(self, query: str) -> ACRAGResult:
        t0 = time.perf_counter()
        draft, entropy, _ = self.draft_probe(query)
        k = self.cfg.tier_for(entropy)
        trace = {"entropy": round(entropy, 4), "tau_high": self.cfg.tau_high, "tau_low": self.cfg.tau_low}

        if k == 0:
            answer, hits, subs = draft, [], []
            trace["path"] = "parametric"
        elif k == self.cfg.tiers[1]:
            hits = self.retriever.search(query, top_k=k)
            answer = self.generate(query, hits)
            subs = []
            trace["path"] = f"hybrid_k{k}"
        else:
            subs = self.decompose(query)
            hits = self.retriever.search_many(subs, top_k=k)
            answer = self.generate(query, hits)
            trace["path"] = f"subquery_hybrid_k{k}"

        return ACRAGResult(
            query=query,
            answer=answer,
            entropy=entropy,
            k=k,
            context=hits,
            sub_queries=subs,
            latency_s=time.perf_counter() - t0,
            trace=trace,
        )

    def batch_answer(self, queries: list[str]) -> list[ACRAGResult]:
        return [self.answer(q) for q in queries]
