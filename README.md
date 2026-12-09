# AC-RAG

Adaptive Confidence-Aware Retrieval-Augmented Generation for low-resource Indic
legal question answering. Training-free: the model reads its own uncertainty
from a 32-token draft and routes the query to `k = 0`, `k = 3` or `k = 8`
hybrid BGE-M3 retrieval. No fine-tuning, no routing classifier.

**Live demo:** https://ac-rag-demo-mn1llr-preview.freebuff.site/

Reference: *Adaptive Confidence-Aware Retrieval-Augmented Generation (AC-RAG)
for Low-Resource Indic Legal Question Answering*, Juveriya Tasneem, Department
of CSE (AI & ML), Nagarjuna College of Engineering and Technology.

Reported results on IndicLegalQA with Llama-3.1-8B-Instruct: **0.742 Token-F1**
(+5.3% over static top-5 hybrid RAG), **86.4% citation faithfulness**, **1.79s**
average latency (-34.2%).

## Live demo

`index.html` + `src/` is an interactive browser demo of the pipeline. It runs
the real routing, BM25 + hashed-dense hybrid retrieval, sub-query decomposition,
`[Doc i]` citation and scoring code on a small corpus of Indian statutes. The
language model is replaced by local stand-ins, so live scores differ from the
GPU benchmark.

The demo has four parts:

1. **Pipeline demo** - pick a question, read the draft entropy U(q), see the tier
   it routes to, the retrieved passages and the cited answer.
2. **Routing lab** - move tau_high, tau_low and the dense weight alpha. Every
   row recomputes tier, k, F1, faithfulness and latency.
3. **Method** - Figure 1 of the paper as a diagram.
4. **Results** - Table 3 and Table 4 with bars.

```bash
npm install
npm run dev   # http://localhost:3000
```

## Python package

```bash
pip install -r requirements.txt

# one query, with the routing trace
python -m acrag.demo --corpus data/corpus.jsonl \
  --query "Can a delayed criminal appeal be admitted and the sentence suspended?"

# full benchmark: zero-shot, static k=5, FLARE-style, AC-RAG
python -m acrag.evaluate --corpus data/corpus.jsonl --queries data/indiclegalqa_sample.jsonl

# no GPU needed, checks the metric wiring
python -m acrag.evaluate --mock
```

## How it works

1. **Draft probe.** Greedy decode at most 32 tokens with `output_scores=True`.
   Compute `U(q) = mean_t H_t(p) / ln 32`, the length-normalized predictive
   entropy (`acrag/entropy.py`).
2. **Route.** `U < tau_high` -> `k = 0`, answer from parametric memory.
   `tau_high <= U <= tau_low` -> `k = 3`, hybrid retrieval.
   `U > tau_low` -> `k = 8`, split the question into sub-queries, then hybrid
   retrieval (`acrag/pipeline.py::decompose`).
3. **Retrieve.** Dense BGE-M3 cosine + BM25, each min-max normalized, fused as
   `alpha * dense + (1 - alpha) * sparse` with `alpha = 0.60`
   (`acrag/retriever.py`).
4. **Generate.** Prompt with the numbered passages, require `[Doc i]` citations.
5. **Score.** Token-F1, ROUGE-L, citation faithfulness, end-to-end latency
   (`acrag/metrics.py`).

## Configuration

Defaults match Table 2 of the paper: `tau_high = 0.35`, `tau_low = 0.85`, tiers
`{0, 3, 8}`, `alpha = 0.60`, 512-word chunks with 64-word overlap, greedy
decoding, max 256 new tokens.

## Layout

```
acrag/            reference implementation (config, entropy, retriever, pipeline, metrics, evaluate)
data/             sample corpus and queries (JSONL)
src/              browser demo (React + TypeScript)
worker/           static asset worker for the hosted build
```

## Notes on the demo numbers

The draft probe in the browser is simulated: entropy needs a language model, so
each demo query carries a target entropy taken from the examples in Section 6.3
of the paper. Retrieval, routing, citation and scoring are real code, so the F1
and faithfulness values on the page come from the local corpus and are smaller
than the GPU benchmark.

## Licence

MIT. The demo corpus quotes Indian statutes for technical demonstration only and
is not legal advice.
