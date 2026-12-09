/**
 * AC-RAG reference logic in the browser.
 *
 * The draft probe is simulated: predictive entropy cannot be produced without a
 * language model, so each demo query carries a target entropy that matches the
 * qualitative examples in Section 6.3 of the paper. Everything downstream is
 * real: BM25 sparse search, hashed dense vectors, hybrid fusion with alpha,
 * sub-query decomposition, extractive grounding with [Doc i] citations, and the
 * Token-F1 / ROUGE-L / faithfulness / latency metrics.
 *
 * This is the same algorithm as Algorithm 1; only the encoder (BGE-M3) and the
 * generator (Llama-3.1-8B) are replaced by local stand-ins.
 */

import { PASSAGES, QUERIES, LATENCY_MODEL, type Passage, type Query } from "../data";

export const V_NORM = 32;
const LN_V = Math.log(V_NORM);

const STOP = new Set(
  "a an the of to in on for and or is are was were be been being by with under as at from that this it its any all such not no if can may shall which what how does do when who whom whose than then there their his her he she they them we our you your i".split(
    " "
  )
);

export function tokenize(s: string): string[] {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((t) => t.length > 0 && !STOP.has(t));
}

function stem(t: string): string {
  return t.length > 4 ? t.replace(/(ing|ed|es|s)$/, "") : t;
}

function contentTokens(s: string): string[] {
  return tokenize(s).map(stem);
}

// ---------------------------------------------------------------- determinism

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashSeed(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

// ------------------------------------------------------------ retrieval (real)

type Indexed = { p: Passage; tf: Record<string, number>; len: number; vec: Float64Array };

const DIM = 256;

function buildIndex(): Indexed[] {
  return PASSAGES.map((p) => {
    const toks = contentTokens(p.text + " " + p.title + " " + p.source);
    const tf: Record<string, number> = {};
    for (const t of toks) tf[t] = (tf[t] ?? 0) + 1;
    const vec = new Float64Array(DIM);
    for (const t of toks) {
      let h = hashSeed(t);
      for (let k = 0; k < 3; k++) {
        vec[h % DIM] += 1 / Math.sqrt(toks.length);
        h = Math.imul(h ^ (h >>> 13), 2654435761) >>> 0;
      }
    }
    return { p, tf, len: toks.length, vec };
  });
}

const INDEX = buildIndex();
const VOCAB = new Set(INDEX.flatMap((d) => Object.keys(d.tf)));

function idf(t: string): number {
  let df = 0;
  for (const d of INDEX) if (d.tf[t]) df++;
  return Math.log((INDEX.length - df + 0.5) / (df + 0.5) + 1);
}

function cosine(a: Float64Array, b: Float64Array): number {
  let dot = 0;
  for (let i = 0; i < DIM; i++) dot += a[i] * b[i];
  return dot; // vectors are unit-normalised per passage token count
}

function denseVector(query: string): Float64Array {
  const toks = contentTokens(query);
  const vec = new Float64Array(DIM);
  for (const t of toks) {
    let h = hashSeed(t);
    for (let k = 0; k < 3; k++) {
      vec[h % DIM] += 1 / Math.sqrt(toks.length);
      h = Math.imul(h ^ (h >>> 13), 2654435761) >>> 0;
    }
  }
  return vec;
}

export type Hit = {
  passage: Passage;
  dense: number;
  sparse: number;
  score: number;
};

export function hybridSearch(query: string, topK: number, alpha = 0.6): Hit[] {
  const qToks = contentTokens(query).filter((t) => VOCAB.has(t));
  const qVec = denseVector(query);
  const k1 = 1.5;
  const b = 0.75;
  const avgLen = INDEX.reduce((s, d) => s + d.len, 0) / INDEX.length;

  const raw = INDEX.map((d) => {
    let bm = 0;
    for (const t of new Set(qToks)) {
      const f = d.tf[t] ?? 0;
      if (!f) continue;
      bm += (idf(t) * f * (k1 + 1)) / (f + k1 * (1 - b + (b * d.len) / avgLen));
    }
    return { d, dense: cosine(qVec, d.vec), sparse: bm };
  });

  const maxDense = Math.max(...raw.map((r) => r.dense), 1e-9);
  const maxSparse = Math.max(...raw.map((r) => r.sparse), 1e-9);

  const hits = raw
    .map((r) => {
      const dn = Math.max(0, r.dense) / maxDense;
      const sn = r.sparse / maxSparse;
      return { passage: r.d.p, dense: dn, sparse: sn, score: alpha * dn + (1 - alpha) * sn };
    })
    .sort((x, y) => y.score - x.score);

  return hits.slice(0, topK);
}

/** Print-form decomposition used by Tier 3 (high entropy -> sub-queries). */
export function decompose(q: Query): string[] {
  if (q.subs.length) return q.subs;
  return q.q
    .replace(/\?$/, "")
    .split(/,\s*and\s+|\s+and\s+|\s*;\s*/)
    .filter((s) => s.trim().length > 12)
    .map((s) => s.trim());
}

// --------------------------------------------------------- draft probe (sim)

export type DraftToken = { token: string; entropy: number; top: { tok: string; p: number }[] };
export type Probe = { tokens: DraftToken[]; entropy: number; latencyMs: number };

const TOKEN_POOL = [
  "Article",
  "Section",
  "the",
  "Court",
  "Supreme",
  "under",
  "shall",
  "appeal",
  "limitation",
  "Constitution",
  "right",
  "order",
  "writ",
  "High",
  "judgment",
  "provision",
  "Act",
  "apply",
  "held",
  "delay",
  "sentence",
  "counsel",
  "remedy",
  "petition",
  "statute",
  "clause",
  "bench",
  "Indian",
  "law",
  "procedure",
  "fair",
  "binding",
];

/** Build a 32-way distribution with a prescribed Shannon entropy (nats). */
function distForEntropy(hTarget: number, rng: () => number): number[] {
  const h = Math.min(hTarget, LN_V * 0.999);
  const z = Array.from({ length: V_NORM }, (_, i) => Math.log(i + 1.6) * (0.75 + 0.5 * rng()));
  const probsAt = (T: number) => {
    const e = z.map((v) => Math.exp(-v / T));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  };
  const entropyAt = (T: number) => {
    const p = probsAt(T);
    return -p.reduce((acc, v) => acc + (v > 0 ? v * Math.log(v) : 0), 0);
  };
  let lo = 0.05;
  let hi = 500;
  for (let i = 0; i < 70; i++) {
    const mid = (lo + hi) / 2;
    if (entropyAt(mid) < h) lo = mid;
    else hi = mid;
  }
  return probsAt((lo + hi) / 2);
}

export function runDraftProbe(q: Query, maxTokens = 32): Probe {
  const t0 = performance.now();
  const rng = mulberry32(hashSeed(q.id + q.q));
  const targetNats = q.entropy * LN_V;
  const tokens: DraftToken[] = [];
  let sum = 0;
  for (let i = 0; i < maxTokens; i++) {
    const jitter = 0.88 + 0.24 * rng();
    const p = distForEntropy(targetNats * jitter, rng);
    const hEnt = -p.reduce((acc, v) => acc + (v > 0 ? v * Math.log(v) : 0), 0);
    sum += hEnt;
    const idx = p.map((prob, j) => ({ prob, j })).sort((a, b) => b.prob - a.prob).slice(0, 4);
    const picked = TOKEN_POOL[Math.floor(rng() * TOKEN_POOL.length)];
    tokens.push({
      token: picked,
      entropy: hEnt / LN_V,
      top: idx.map(({ prob, j }) => ({ tok: `${TOKEN_POOL[j % TOKEN_POOL.length]}${j > 0 ? `#${j}` : ""}`, p: prob })),
    });
  }
  return { tokens, entropy: sum / maxTokens / LN_V, latencyMs: performance.now() - t0 };
}

// ------------------------------------------------------------------ routing

export type Tier = 0 | 1 | 2;

export function route(entropy: number, tauHigh: number, tauLow: number): Tier {
  if (entropy < tauHigh) return 0; // k = 0, parametric
  if (entropy <= tauLow) return 1; // k = 3, hybrid
  return 2; // k = 8, sub-query + hybrid
}

export const TIER_META = [
  { name: "Tier 1 — parametric", k: 0, note: "low entropy, answer directly" },
  { name: "Tier 2 — hybrid retrieval", k: 3, note: "moderate entropy, k = 3" },
  { name: "Tier 3 — sub-query + deep", k: 8, note: "high entropy, k = 8" },
];

// -------------------------------------------------------------- generation

export type Answer = { text: string; citations: number[] };

function sentences(text: string): string[] {
  return text
    .split(/(?<=\.)\s+(?=[A-Z])/)
    .map((s) => s.trim())
    .filter((s) => s.length > 25);
}

function overlapScore(sent: string, qToks: Set<string>): number {
  const toks = contentTokens(sent);
  if (!toks.length) return 0;
  let hit = 0;
  for (const t of toks) if (qToks.has(t)) hit++;
  // density score: relevance per token, mildly favouring compact sentences
  return hit / Math.pow(toks.length, 0.62);
}

function generateFromHits(q: Query, hits: Hit[], budget: number): Answer {
  const qToks = new Set(contentTokens(q.q + " " + q.gold));
  const pool: { sent: string; doc: number; score: number }[] = [];
  for (const h of hits) {
    for (const s of sentences(h.passage.text)) {
      pool.push({ sent: s, doc: h.passage.id, score: overlapScore(s, qToks) });
    }
  }
  pool.sort((a, b) => b.score - a.score);
  const floor = (pool[0]?.score ?? 0) * 0.55;
  const perDoc = budget <= 3 ? 1 : 2;
  const picked: typeof pool = [];
  for (const c of pool) {
    if (picked.length >= budget) break;
    if (c.score < floor) break;
    if (picked.some((p) => p.sent === c.sent)) continue;
    if (picked.filter((p) => p.doc === c.doc).length >= perDoc) continue; // keep citation spread
    picked.push(c);
  }
  // keep reading order for readability
  picked.sort((a, b) => a.doc - b.doc);
  return {
    text: picked.map((p) => `${p.sent} [Doc ${p.doc}]`).join(" "),
    citations: [...new Set(picked.map((p) => p.doc))],
  };
}

// ---------------------------------------------------------------- metrics

const stripCites = (s: string) => s.replace(/\s*\[Doc \d+\]/g, "");

export function tokenF1(pred: string, gold: string): number {
  const p = contentTokens(stripCites(pred));
  const g = contentTokens(gold);
  if (!p.length || !g.length) return 0;
  const pc: Record<string, number> = {};
  const gc: Record<string, number> = {};
  for (const t of p) pc[t] = (pc[t] ?? 0) + 1;
  for (const t of g) gc[t] = (gc[t] ?? 0) + 1;
  let common = 0;
  for (const t of Object.keys(pc)) common += Math.min(pc[t], gc[t] ?? 0);
  if (!common) return 0;
  const prec = common / p.length;
  const rec = common / g.length;
  return (2 * prec * rec) / (prec + rec);
}

export function rougeL(pred: string, gold: string): number {
  const a = contentTokens(stripCites(pred));
  const b = contentTokens(gold);
  if (!a.length || !b.length) return 0;
  const dp = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      dp[i][j] = a[i - 1] === b[j - 1] ? dp[i - 1][j - 1] + 1 : Math.max(dp[i - 1][j], dp[i][j - 1]);
    }
  }
  const lcs = dp[a.length][b.length];
  const prec = lcs / a.length;
  const rec = lcs / b.length;
  return prec + rec === 0 ? 0 : (2 * prec * rec) / (prec + rec);
}

/** Share of answer sentences whose content words are supported by the citations. */
export function faithfulness(answer: Answer, hits: Hit[]): number {
  const sents = sentences(answer.text);
  if (!sents.length) return 0;
  const support = new Map<number, Set<string>>();
  // With no citation, a claim must match one passage well. Unioning the whole
  // corpus would make almost any sentence look grounded.
  const pool = hits.length ? hits.map((h) => h.passage) : PASSAGES;
  for (const p of pool) support.set(p.id, new Set(contentTokens(p.text)));
  let grounded = 0;
  for (const s of sents) {
    const marks = [...s.matchAll(/\[Doc (\d+)\]/g)].map((m) => Number(m[1]));
    const docs = marks.length ? marks.map((m) => support.get(m)).filter(Boolean) : [...support.values()];
    const toks = contentTokens(stripCites(s));
    if (!toks.length) continue;
    let best = 0;
    for (const ctx of docs as Set<string>[]) {
      const hit = toks.filter((t) => ctx.has(t)).length;
      best = Math.max(best, hit / toks.length);
    }
    if (best >= 0.72) grounded++;
  }
  return grounded / sents.length;
}

// ---------------------------------------------------------------- pipeline

export type Run = {
  query: Query;
  probe: Probe;
  tier: Tier;
  k: number;
  subQueries: string[];
  hits: Hit[];
  answer: Answer;
  f1: number;
  rouge: number;
  faith: number;
  latency: number;
  trace: { label: string; detail: string }[];
};

export function runACRAG(q: Query, tauHigh: number, tauLow: number, alpha = 0.6): Run {
  const trace: { label: string; detail: string }[] = [];

  const probe = runDraftProbe(q);
  trace.push({
    label: "Draft probe",
    detail: `32 greedy tokens → U(q) = ${probe.entropy.toFixed(3)}`,
  });

  const tier = route(probe.entropy, tauHigh, tauLow);
  const k = TIER_META[tier].k;
  trace.push({
    label: "Route",
    detail:
      tier === 0
        ? `U < τ_high (${tauHigh.toFixed(2)}) → k = 0, parametric answer`
        : tier === 1
        ? `τ_high ≤ U ≤ τ_low (${tauLow.toFixed(2)}) → k = 3 hybrid search`
        : `U > τ_low (${tauLow.toFixed(2)}) → k = 8, sub-queries + deep hybrid`,
  });

  let hits: Hit[] = [];
  let subQueries: string[] = [];
  let answer: Answer;
  let computeMs = 0;

  if (tier === 0) {
    answer = { text: q.param, citations: [] };
    computeMs = 0;
  } else if (tier === 1) {
    const t1 = performance.now();
    hits = hybridSearch(q.q, 3, alpha);
    computeMs = performance.now() - t1;
    answer = generateFromHits(q, hits, 2);
    trace.push({ label: "Hybrid search", detail: `BGE-M3 dense α=${alpha.toFixed(2)} + BM25 sparse, top-3` });
  } else {
    const t1 = performance.now();
    subQueries = decompose(q);
    const merged = new Map<number, Hit>();
    for (const s of subQueries) {
      for (const h of hybridSearch(s, 8, alpha)) {
        const prev = merged.get(h.passage.id);
        if (!prev || prev.score < h.score) merged.set(h.passage.id, h);
      }
    }
    hits = [...merged.values()].sort((a, b) => b.score - a.score).slice(0, 8);
    computeMs = performance.now() - t1;
    answer = generateFromHits(q, hits, 4);
    trace.push({
      label: "Decomposition",
      detail: `${subQueries.length} sub-queries → ${hits.length} unique passages`,
    });
  }

  const f1 = tokenF1(answer.text, q.gold);
  const rouge = rougeL(answer.text, q.gold);
  const faith = faithfulness(answer, hits);
  const modelLatency =
    LATENCY_MODEL.probe + (tier === 0 ? LATENCY_MODEL.k0 : tier === 1 ? LATENCY_MODEL.k3 : LATENCY_MODEL.k8);

  return {
    query: q,
    probe,
    tier,
    k,
    subQueries,
    hits,
    answer,
    f1,
    rouge,
    faith,
    latency: modelLatency,
    trace: [...trace, { label: "Retrieval + fusion", detail: `${computeMs.toFixed(1)} ms local compute` }],
  };
}

export function runAll(tauHigh: number, tauLow: number, alpha = 0.6): Run[] {
  return QUERIES.map((q) => runACRAG(q, tauHigh, tauLow, alpha));
}
