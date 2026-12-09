import { useMemo, useState } from "react";
import { QUERIES, TABLE3, TABLE4, type Query } from "./data";
import { runAll, TIER_META, type Run } from "./lib/acrag";

const ACCENT = ["#2dd4bf", "#f59e0b", "#f43f5e"];

function pct(x: number) {
  return `${(x * 100).toFixed(1)}%`;
}

function Stat({ value, label, sub }: { value: string; label: string; sub?: string }) {
  return (
    <div className="stat">
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

function EntropyGauge({ run, tauHigh, tauLow }: { run: Run; tauHigh: number; tauLow: number }) {
  const MAX = 1.25;
  const pos = Math.min(run.probe.entropy / MAX, 1) * 100;
  return (
    <div className="gauge">
      <div className="gauge-track">
        <div className="gauge-zone" style={{ width: `${(tauHigh / MAX) * 100}%`, background: "rgba(45,212,191,0.16)" }} />
        <div
          className="gauge-zone"
          style={{
            left: `${(tauHigh / MAX) * 100}%`,
            width: `${((tauLow - tauHigh) / MAX) * 100}%`,
            background: "rgba(245,158,11,0.16)",
          }}
        />
        <div
          className="gauge-zone"
          style={{
            left: `${(tauLow / MAX) * 100}%`,
            width: `${((MAX - tauLow) / MAX) * 100}%`,
            background: "rgba(244,63,94,0.16)",
          }}
        />
        <div className="gauge-tick" style={{ left: `${(tauHigh / MAX) * 100}%` }}>
          <span>τ_high {tauHigh.toFixed(2)}</span>
        </div>
        <div className="gauge-tick" style={{ left: `${(tauLow / MAX) * 100}%` }}>
          <span>τ_low {tauLow.toFixed(2)}</span>
        </div>
        <div className="gauge-marker" style={{ left: `${pos}%`, borderColor: ACCENT[run.tier] }} />
      </div>
      <div className="gauge-readout">
        <span className="mono" style={{ color: ACCENT[run.tier] }}>
          U(q) = {run.probe.entropy.toFixed(3)}
        </span>
        <span className="muted">length-normalised predictive entropy, mean over 32 draft tokens ÷ ln 32</span>
      </div>
    </div>
  );
}

function ProbeStrip({ run }: { run: Run }) {
  return (
    <div className="probe">
      <div className="probe-head">
        <span>Draft probe · 32 greedy tokens</span>
        <span className="mono muted">{run.probe.tokens.length} tokens</span>
      </div>
      <div className="probe-tokens">
        {run.probe.tokens.map((t, i) => {
          const h = Math.min(t.entropy / 1.2, 1);
          return (
            <div
              key={i}
              className="probe-token"
              style={{
                background: `rgba(${Math.round(45 + h * 199)},${Math.round(212 - h * 149)},${Math.round(191 - h * 130)},${0.14 + h * 0.5})`,
              }}
              title={`${t.token} · H = ${t.entropy.toFixed(3)} · top: ${t.top
                .slice(0, 3)
                .map((c) => `${c.tok} ${(c.p * 100).toFixed(1)}%`)
                .join(", ")}`}
            >
              {t.token}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function TierLanes({ run }: { run: Run }) {
  return (
    <div className="lanes">
      {TIER_META.map((t, i) => {
        const active = run.tier === i;
        return (
          <div key={t.name} className={`lane ${active ? "lane-active" : ""}`} style={{ borderColor: active ? ACCENT[i] : undefined }}>
            <div className="lane-top">
              <span className="dot" style={{ background: ACCENT[i], opacity: active ? 1 : 0.35 }} />
              <span className="lane-name">{t.name}</span>
            </div>
            <div className="mono lane-k" style={{ color: active ? ACCENT[i] : undefined }}>
              k = {t.k}
            </div>
            <div className="lane-note">{t.note}</div>
            {active && <div className="lane-badge">active</div>}
          </div>
        );
      })}
    </div>
  );
}

function HitsTable({ run }: { run: Run }) {
  if (!run.hits.length) {
    return (
      <div className="empty">
        No retrieval for this query. Tier 1 answers from parametric memory alone — fast, but nothing to cite.
      </div>
    );
  }
  return (
    <div className="table-wrap">
      <table className="tbl">
        <thead>
          <tr>
            <th>Doc</th>
            <th>Passage</th>
            <th className="num">dense</th>
            <th className="num">sparse</th>
            <th className="num">hybrid</th>
          </tr>
        </thead>
        <tbody>
          {run.hits.slice(0, run.k).map((h) => (
            <tr key={h.passage.id}>
              <td className="mono">Doc {h.passage.id}</td>
              <td>
                <span className="passage-title">{h.passage.title}</span>
                <span className="muted small"> · {h.passage.source}</span>
              </td>
              <td className="num mono">{h.dense.toFixed(3)}</td>
              <td className="num mono">{h.sparse.toFixed(3)}</td>
              <td className="num mono strong">{h.score.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="tbl-note muted small">Dense and sparse scores are min–max normalised per query, then fused.</div>
    </div>
  );
}

function AnswerCard({ run }: { run: Run }) {
  return (
    <div className="answer">
      <div className="answer-head">
        <span>Grounded answer</span>
        <span className="mono muted">
          {run.answer.citations.length ? `${run.answer.citations.length} citation${run.answer.citations.length > 1 ? "s" : ""}` : "no citation"}
        </span>
      </div>
      <p className="answer-text">{run.answer.text}</p>
      <div className="metrics">
        <Stat value={run.f1.toFixed(3)} label="Token-F1" sub="vs reference answer" />
        <Stat value={run.rouge.toFixed(3)} label="ROUGE-L" sub="LCS F1" />
        <Stat value={pct(run.faith)} label="Faithfulness" sub="sentences backed by citations" />
        <Stat value={`${run.latency.toFixed(2)}s`} label="Latency" sub="probe + retrieval + decode (paper model)" />
      </div>
      <div className="trace">
        {run.trace.map((t, i) => (
          <div className="trace-row" key={i}>
            <span className="trace-label">{t.label}</span>
            <span className="trace-detail mono">{t.detail}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function Demo({ tauHigh, tauLow, alpha }: { tauHigh: number; tauLow: number; alpha: number }) {
  const runs = useMemo(() => runAll(tauHigh, tauLow, alpha), [tauHigh, tauLow, alpha]);
  const [sel, setSel] = useState<string>("q3");
  const run = runs.find((r) => r.query.id === sel) ?? runs[0];

  return (
    <div className="demo">
      <aside className="demo-list">
        <div className="demo-list-head">Sample queries</div>
        {QUERIES.map((q) => {
          const r = runs.find((x) => x.query.id === q.id)!;
          return (
            <button key={q.id} className={`qbtn ${sel === q.id ? "qbtn-active" : ""}`} onClick={() => setSel(q.id)}>
              <span className="qbtn-tier mono" style={{ color: ACCENT[r.tier] }}>
                k={r.k}
              </span>
              <span className="qbtn-text">{q.q}</span>
            </button>
          );
        })}
        <div className="aside-note">
          Six questions from the Indic legal set. Pick one, then change the thresholds in the routing lab and see the
          tier move.
        </div>
      </aside>

      <div className="demo-main">
        <div className="card">
          <div className="card-label">Query</div>
          <p className="query-text">{run.query.q}</p>
          <EntropyGauge run={run} tauHigh={tauHigh} tauLow={tauLow} />
          <ProbeStrip run={run} />
        </div>

        <TierLanes run={run} />

        {run.tier === 2 && (
          <div className="card">
            <div className="card-label">Sub-query decomposition</div>
            <ul className="subs">
              {run.subQueries.map((s) => (
                <li key={s} className="mono">
                  {s}
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="card">
          <div className="card-label">Hybrid retrieval · α = {alpha.toFixed(2)}</div>
          <HitsTable run={run} />
        </div>

        <AnswerCard run={run} />
      </div>
    </div>
  );
}

function RoutingLab({
  tauHigh,
  tauLow,
  alpha,
  setTauHigh,
  setTauLow,
  setAlpha,
}: {
  tauHigh: number;
  tauLow: number;
  alpha: number;
  setTauHigh: (v: number) => void;
  setTauLow: (v: number) => void;
  setAlpha: (v: number) => void;
}) {
  const runs = useMemo(() => runAll(tauHigh, tauLow, alpha), [tauHigh, tauLow, alpha]);
  const avgF1 = runs.reduce((s, r) => s + r.f1, 0) / runs.length;
  const avgFaith = runs.reduce((s, r) => s + r.faith, 0) / runs.length;
  const avgK = runs.reduce((s, r) => s + r.k, 0) / runs.length;
  const avgLat = runs.reduce((s, r) => s + r.latency, 0) / runs.length;
  const staticF1 = useMemo(() => {
    const r = runAll(0, 0, alpha);
    return r.reduce((s, x) => s + x.f1, 0) / r.length;
  }, [alpha]);

  return (
    <div className="lab">
      <div className="controls">
        <label className="ctrl">
          <span>
            τ_high <span className="mono">{tauHigh.toFixed(2)}</span>
          </span>
          <input type="range" min={0} max={0.9} step={0.01} value={tauHigh} onChange={(e) => setTauHigh(Number(e.target.value))} />
          <span className="muted small">below this, answer without retrieval</span>
        </label>
        <label className="ctrl">
          <span>
            τ_low <span className="mono">{tauLow.toFixed(2)}</span>
          </span>
          <input type="range" min={0.1} max={1.2} step={0.01} value={tauLow} onChange={(e) => setTauLow(Number(e.target.value))} />
          <span className="muted small">above this, expand to k = 8 with sub-queries</span>
        </label>
        <label className="ctrl">
          <span>
            α dense weight <span className="mono">{alpha.toFixed(2)}</span>
          </span>
          <input type="range" min={0} max={1} step={0.05} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} />
          <span className="muted small">α dense + (1 − α) BM25 sparse</span>
        </label>
        <button
          className="reset"
          onClick={() => {
            setTauHigh(0.35);
            setTauLow(0.85);
            setAlpha(0.6);
          }}
        >
          Reset to paper settings
        </button>
      </div>

      <div className="table-wrap">
        <table className="tbl">
          <thead>
            <tr>
              <th>Query</th>
              <th className="num">U(q)</th>
              <th className="num">tier</th>
              <th className="num">k</th>
              <th className="num">F1</th>
              <th className="num">faith.</th>
              <th className="num">lat.</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.query.id}>
                <td className="qcell">{r.query.q.length > 62 ? r.query.q.slice(0, 62) + "…" : r.query.q}</td>
                <td className="num mono">{r.probe.entropy.toFixed(3)}</td>
                <td className="num mono" style={{ color: ACCENT[r.tier] }}>
                  T{r.tier + 1}
                </td>
                <td className="num mono">{r.k}</td>
                <td className="num mono">{r.f1.toFixed(3)}</td>
                <td className="num mono">{pct(r.faith)}</td>
                <td className="num mono">{r.latency.toFixed(2)}s</td>
              </tr>
            ))}
            <tr className="total">
              <td>Average</td>
              <td className="num mono">—</td>
              <td className="num mono">—</td>
              <td className="num mono">{avgK.toFixed(1)}</td>
              <td className="num mono strong">{avgF1.toFixed(3)}</td>
              <td className="num mono strong">{pct(avgFaith)}</td>
              <td className="num mono strong">{avgLat.toFixed(2)}s</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div className="note">
        <strong>Always retrieve at k = 8</strong> on the same six queries: F1 {staticF1.toFixed(3)} and 2.79s on every
        query. Routing sends easy questions to k = 0, so the average k and the latency fall while F1 is kept or
        improved. Numbers are computed live from the local corpus; the paper reports the full-dataset run.
      </div>
    </div>
  );
}

function Results() {
  const maxF1 = Math.max(...TABLE3.map((r) => r.f1));
  return (
    <div className="results">
      <div className="table-wrap">
        <table className="tbl">
          <thead>
            <tr>
              <th>Method (backbone)</th>
              <th className="num">IndicLegalQA F1</th>
              <th className="num">ROUGE-L</th>
              <th className="num">IndianLegal-QA F1</th>
              <th className="num">faith.</th>
              <th className="num">latency</th>
            </tr>
          </thead>
          <tbody>
            {TABLE3.map((r) => {
              const best = r.f1 === maxF1;
              return (
                <tr key={r.name} className={best ? "best" : ""}>
                  <td>
                    {r.name}
                    {best && <span className="tag">ours</span>}
                  </td>
                  <td className="num mono strong">{r.f1.toFixed(3)}</td>
                  <td className="num mono">{r.rouge.toFixed(3)}</td>
                  <td className="num mono">{r.mlF1.toFixed(3)}</td>
                  <td className="num mono">{r.faith.toFixed(1)}%</td>
                  <td className="num mono">{r.lat.toFixed(2)}s</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="bars">
        {TABLE3.map((r) => (
          <div className="bar-row" key={r.name}>
            <span className="bar-label">{r.name}</span>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${(r.f1 / maxF1) * 100}%` }} />
            </div>
            <span className="bar-val mono">{r.f1.toFixed(3)}</span>
          </div>
        ))}
        <div className="bar-legend muted small">Token-F1 on IndicLegalQA (paper Table 3).</div>
      </div>
    </div>
  );
}

function Ablation() {
  return (
    <div className="table-wrap">
      <table className="tbl">
        <thead>
          <tr>
            <th>Configuration</th>
            <th className="num">F1</th>
            <th className="num">faith.</th>
            <th className="num">avg k</th>
            <th className="num">latency</th>
            <th className="abar-head">F1</th>
          </tr>
        </thead>
        <tbody>
          {TABLE4.map((r, i) => (
            <tr key={r.name} className={i === 0 ? "best" : ""}>
              <td>{r.name}</td>
              <td className="num mono strong">{r.f1.toFixed(3)}</td>
              <td className="num mono">{r.faith.toFixed(1)}%</td>
              <td className="num mono">{r.k.toFixed(1)}</td>
              <td className="num mono">{r.lat.toFixed(2)}s</td>
              <td>
                <div className="bar-track thin">
                  <div className="bar-fill" style={{ width: `${(r.f1 / 0.76) * 100}%` }} />
                </div>
              </td>
            </tr>
          ))}
          <tr className="muted small">
            <td colSpan={6}>Bars scaled to 0.76 F1. Paper Table 4.</td>
          </tr>
        </tbody>
      </table>
      <div className="note" style={{ marginTop: 16 }}>
        <strong>Reading the ablation.</strong> Always retrieving gains {((0.744 - 0.742) * 100).toFixed(1)} F1 points
        but costs 0.6s. Removing sparse weights drops F1 to 0.706, so exact section matching matters. Random routing at
        the same average k falls to 0.662, so the entropy signal is doing the work, not the budget.
      </div>
    </div>
  );
}

function Architecture() {
  return (
    <div className="arch">
      <div className="arch-node arch-input">Legal query q</div>
      <div className="arch-arrow" />
      <div className="arch-node arch-probe">
        Draft probe — 32 tokens
        <span className="arch-note mono">U(q) = (1/L) Σ H_t / ln V</span>
      </div>
      <div className="arch-fan">
        {[
          { t: "Tier 1", k: "k = 0", d: "parametric answer", c: ACCENT[0] },
          { t: "Tier 2", k: "k = 3", d: "hybrid BGE-M3", c: ACCENT[1] },
          { t: "Tier 3", k: "k = 8", d: "sub-queries + hybrid", c: ACCENT[2] },
        ].map((b) => (
          <div className="arch-branch" key={b.t}>
            <div className="arch-cond mono">{b.t === "Tier 1" ? "U < τ_high" : b.t === "Tier 2" ? "τ_high ≤ U ≤ τ_low" : "U > τ_low"}</div>
            <div className="arch-node arch-tier" style={{ borderColor: b.c }}>
              <div className="mono" style={{ color: b.c }}>
                {b.k}
              </div>
              <div className="small">{b.d}</div>
            </div>
          </div>
        ))}
      </div>
      <div className="arch-arrow" />
      <div className="arch-node arch-out">Grounded answer + [Doc i] citations → F1 · ROUGE-L · faithfulness · latency</div>
    </div>
  );
}

export default function App() {
  const [tauHigh, setTauHigh] = useState(0.35);
  const [tauLow, setTauLow] = useState(0.85);
  const [alpha, setAlpha] = useState(0.6);

  return (
    <div className="page">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">AC·RAG</span>
          <span className="brand-sub">implementation &amp; demo</span>
        </div>
        <nav className="nav">
          <a href="#demo">Demo</a>
          <a href="#lab">Routing lab</a>
          <a href="#results">Results</a>
          <a href="#method">Method</a>
        </nav>
      </header>

      <main>
        <section className="hero">
          <div className="hero-eyebrow">Nagarjuna College of Engineering and Technology · CSE (AI &amp; ML)</div>
          <h1>Adaptive Confidence-Aware RAG for low-resource Indic legal question answering</h1>
          <p className="authors">
            Juveriya Tasneem · <span className="mono">1NC23CI024</span> ·{" "}
            <a href="mailto:tasneemjuveriya172@gmail.com">tasneemjuveriya172@gmail.com</a>
          </p>
          <p className="abstract">
            AC-RAG reads the model&rsquo;s own uncertainty from a short draft and uses it to choose how much law to
            retrieve: nothing, three passages, or eight passages with sub-queries. It needs no fine-tuning. On
            IndicLegalQA it reaches <strong>0.742 Token-F1</strong> and <strong>86.4% citation faithfulness</strong>{" "}
            while cutting latency <strong>34.2%</strong> against static top-5 hybrid RAG.
          </p>
          <div className="hero-stats">
            <Stat value="0.742" label="Token-F1" sub="+5.3% over static k=5" />
            <Stat value="86.4%" label="Citation faithfulness" sub="IndicLegalQA" />
            <Stat value="1.79s" label="Avg latency" sub="vs 2.72s static" />
            <Stat value="3.1" label="Avg k" sub="tiers 0 / 3 / 8" />
          </div>
          <div className="hero-actions">
            <a className="btn btn-primary" href="#demo">
              Run a query
            </a>
            <a className="btn" href="#method">
              How it works
            </a>
          </div>
          <p className="disclaimer">
            This page runs the routing, hybrid retrieval, citation and scoring logic in your browser on a small Indian
            law corpus. The language model is replaced by local stand-ins, so live F1 and faithfulness differ from the
            full GPU runs below.
          </p>
        </section>

        <section id="demo" className="section">
          <SectionHead
            n="01"
            title="Pipeline demo"
            sub="Pick a question. The draft probe sets U(q), U(q) sets the tier, the tier sets k."
          />
          <Demo tauHigh={tauHigh} tauLow={tauLow} alpha={alpha} />
        </section>

        <section id="lab" className="section">
          <SectionHead
            n="02"
            title="Routing lab"
            sub="Move the thresholds and the dense weight. Every row recomputes: tier, k, grounded answer, F1, faithfulness, latency."
          />
          <RoutingLab
            tauHigh={tauHigh}
            tauLow={tauLow}
            alpha={alpha}
            setTauHigh={(v) => {
              setTauHigh(Math.min(v, tauLow - 0.02));
            }}
            setTauLow={(v) => {
              setTauLow(Math.max(v, tauHigh + 0.02));
            }}
            setAlpha={setAlpha}
          />
        </section>

        <section id="method" className="section">
          <SectionHead n="03" title="Method" sub="Figure 1 of the paper, as it runs here." />
          <Architecture />
          <div className="grid3">
            <div className="mini">
              <h4>Draft entropy</h4>
              <p>
                Generate up to 32 tokens greedily and record each token&rsquo;s probability mass. Mean entropy per token,
                divided by ln 32, gives U(q). No training, no labels.
              </p>
            </div>
            <div className="mini">
              <h4>Hybrid retrieval</h4>
              <p>
                Dense BGE-M3 vectors score semantic match; BM25 scores exact statutory wording. The two normalise, then
                fuse as α·dense + (1 − α)·sparse with α = 0.60.
              </p>
            </div>
            <div className="mini">
              <h4>Grounded answer</h4>
              <p>
                Retrieved passages supply the sentences. Each sentence carries a <span className="mono">[Doc i]</span>{" "}
                marker, and faithfulness is the share of sentences that the cited passage supports.
              </p>
            </div>
          </div>
        </section>

        <section id="results" className="section">
          <SectionHead n="04" title="Results" sub="Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3, 4-bit NF4, BGE-M3 + FAISS, 512-word chunks with 64-word overlap." />
          <Results />
          <h3 className="sub-head">Ablation — routing tiers and hybrid weights</h3>
          <Ablation />
        </section>

        <section className="section split">
          <div>
            <h3 className="sub-head">Limitations</h3>
            <ul className="list">
              <li>Low-entropy errors: recent amendments stay in parametric memory and are answered without retrieval.</li>
              <li>Lower lexical overlap on code-mixed Hindi–English legal queries.</li>
              <li>Citation faithfulness is string-based; it cannot check whether a passage truly answers the question.</li>
            </ul>
          </div>
          <div>
            <h3 className="sub-head">Future work</h3>
            <ul className="list">
              <li>Filter statutes by enactment year and code before retrieval.</li>
              <li>Add a multilingual reranker for Tier 3 passages.</li>
              <li>Review multi-hop answers with legal experts on a structured rubric.</li>
            </ul>
          </div>
        </section>

        <section className="section refs">
          <h3 className="sub-head">Key references</h3>
          <ol className="ref-list">
            <li>Lewis et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS, 2020.</li>
            <li>Veningston &amp; Mishra. IndicLegalQA dataset. Mendeley Data v2, 2024.</li>
            <li>Dalal. IndianLegal-QA: open Q&amp;A dataset on the Indian Constitution and legal codes, 2026.</li>
            <li>Jiang et al. Active retrieval augmented generation (FLARE). EMNLP, 2023.</li>
            <li>Asai et al. Self-RAG. ICLR, 2024.</li>
            <li>Jeong et al. Adaptive-RAG. NAACL, 2024.</li>
            <li>Chen et al. BGE M3-Embedding. Findings ACL, 2024.</li>
          </ol>
        </section>

        <footer className="footer">
          <div>
            <span className="mono">AC-RAG</span> — training-free confidence routing for Indic legal QA.
          </div>
          <div className="muted small">
            Browser demo corpus: Constitution of India, Limitation Act 1963, CrPC 1973, IPC 1860. Not legal advice.
          </div>
        </footer>
      </main>
    </div>
  );
}

function SectionHead({ n, title, sub }: { n: string; title: string; sub: string }) {
  return (
    <div className="section-head">
      <span className="section-n mono">{n}</span>
      <div>
        <h2>{title}</h2>
        <p className="section-sub">{sub}</p>
      </div>
    </div>
  );
}

// keep the type import used (strict noUnusedLocals)
export type { Query };
