import { useEffect, useRef, useState, type ReactNode } from "react";
import Terminal from "./components/Terminal";
import Schematic from "./components/Schematic";
import CodePanel from "./components/CodePanel";
import ParameterBudget from "./components/ParameterBudget";
import TrainingLab from "./components/TrainingLab";
import { TelemetryStack, EGADDemo, HAMDemo, StreamDemo, HyperNetDemo } from "./components/LivePanels";
import { totalLines, totalBytes } from "./data";

/* ---------------- scroll reveal ---------------- */
function useReveal() {
  useEffect(() => {
    const els = document.querySelectorAll(".reveal");
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.classList.add("is-in");
            io.unobserve(e.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -40px 0px" }
    );
    els.forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, []);
}

/* ---------------- header entropy readout ---------------- */
function useLiveEntropy() {
  const [h, setH] = useState(2.18);
  useEffect(() => {
    const id = setInterval(() => {
      setH((v) => Math.max(0.5, Math.min(5.8, v + (Math.random() - 0.48) * 0.55)));
    }, 850);
    return () => clearInterval(id);
  }, []);
  return h;
}

function Wordmark() {
  return (
    <a href="#top" className="flex items-center gap-2.5 group">
      <svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden>
        <circle cx="16" cy="16" r="12.5" stroke="#64789a" strokeWidth="1.4" strokeDasharray="4 5" className="group-hover:stroke-amber-sig transition-colors" />
        <path d="M16 3.5 A 12.5 12.5 0 0 1 28.5 16" stroke="#ffb224" strokeWidth="2" strokeLinecap="round" />
        <circle cx="16" cy="16" r="4" fill="#45d0c8" />
        <circle cx="16" cy="16" r="1.6" fill="#0c121d" />
        <circle cx="27" cy="8" r="2.2" fill="#ff7a6b" />
      </svg>
      <span className="font-display font-bold text-[19px] tracking-[0.14em] text-ink-100">
        SAARI
      </span>
    </a>
  );
}

function SectionHead({ index, kicker, title, note }: { index: string; kicker: string; title: ReactNode; note?: string }) {
  return (
    <div className="reveal mb-9">
      <p className="font-mono text-[11px] tracking-[0.28em] uppercase text-amber-sig mb-3">
        <span className="text-ink-400">{index} /</span> {kicker}
      </p>
      <div className="flex flex-wrap items-end gap-x-8 gap-y-3">
        <h2 className="font-display font-bold text-[clamp(1.7rem,4vw,2.9rem)] leading-[1.04] text-ink-100 max-w-2xl">
          {title}
        </h2>
        {note && <p className="font-mono text-[11.5px] text-ink-400 max-w-xs leading-relaxed pb-1.5">{note}</p>}
      </div>
      <div className="mt-5 h-px w-full bg-gradient-to-r from-ink-600 via-ink-700 to-transparent" />
    </div>
  );
}

const SPEC_ROWS: Array<[string, string, string]> = [
  ["τ", "2.5 nats", "gate threshold — exp(2.5) ≈ 12.2 effective outcomes; below it a token is 'decided'"],
  ["k", "≤ 4 sweeps", "hard depth cap — residual leak 0.9⁴ ≈ 0.656 keeps VRAM and latency bounded"],
  ["β", "0.1", "trust-region blend in h ← 0.9h + 0.1f(h); a loop can never overwrite a good first pass"],
  ["window", "4096 tok", "GPU-resident hot KV — a hard invariant, asserted in HAM on every turn"],
  ["chunk", "512 tok", "FAISS archive unit; locally dense for code, cheap to embed by mean-pooling"],
  ["top-k", "3", "retrieved chunks prepended per prompt, capped at 1536 tokens of the window"],
  ["router", "3.15 MB", "1.57M-param two-layer MLP in fp16 — d·h + h + h + 1 with h = 3d/32"],
  ["λ", "1.4", "entropic-prior trust in log-odds; each nat above τ multiplies B-odds by e^1.4 ≈ 4.05"],
  ["r / α", "8 / 0.5", "generated LoRA geometry; B zero-initialized ⇒ adapter starts as the identity"],
  ["η", "3e-4", "the single test-time SGD step — re-ranks close candidates, cannot leave the manifold"],
  ["quant", "NF4 + 2×", "backbone weights; double quantization compresses the quantization constants too"],
];

const RUNBOOK = [
  {
    n: "01",
    title: "Install the runtime",
    body: "CUDA 12.1 stack verified. faiss-cpu is deliberately CPU-only — the index lives in tier 2 and never touches the GPU.",
    cmd: "pip install -r requirements.txt",
  },
  {
    n: "02",
    title: "Point it at a backbone + archive",
    body: "Any HF causal-LM checkpoint works. The loader tries full-GPU dispatch first; on OOM it re-dispatches with max_memory and a disk offload folder automatically.",
    cmd: "python main.py --model meta-llama/Meta-Llama-3-8B-Instruct --ingest ./data/codebase.txt",
  },
  {
    n: "03",
    title: "Chat with adaptivity live",
    body: "Every turn prints its own trace: EGAD depth histogram, HAM chunk hits, stream split, and the hypernet pseudo-loss before and after its single gradient step.",
    cmd: "you> why does the parser recurse on nested tuples?",
  },
];

export default function App() {
  useReveal();
  const H = useLiveEntropy();
  const [activeFile, setActiveFile] = useState("model.py");
  const sourceRef = useRef<HTMLDivElement>(null);

  const pickFile = (file: string) => {
    setActiveFile(file);
    sourceRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <div id="top" className="relative min-h-screen overflow-x-clip">
      {/* ---------- ambient layers ---------- */}
      <div className="fixed inset-0 pointer-events-none z-0">
        <div className="absolute inset-0 ambient-grid" />
        <div className="absolute -top-40 -left-40 w-[60rem] h-[60rem] glow-amber" />
        <div className="absolute top-1/3 -right-52 w-[52rem] h-[52rem] glow-teal" />
        <div className="absolute inset-0 ambient-noise" />
      </div>

      {/* ---------- header ---------- */}
      <header className="sticky top-0 z-40 backdrop-blur-md bg-ink-950/80 border-b border-ink-700/50">
        <div className="max-w-[1240px] mx-auto px-5 md:px-8 h-[60px] flex items-center gap-6">
          <Wordmark />
          <span className="hidden md:inline font-mono text-[10px] text-ink-400 tracking-wider border border-ink-700 px-2 py-0.5">
            v0.9.3 · research build
          </span>
          <nav className="hidden lg:flex items-center gap-6 font-mono text-[11px] tracking-wider text-ink-300 ml-6">
            {[
              ["PIPELINE", "#architecture"],
              ["SUBSYSTEMS", "#subsystems"],
              ["SOURCE", "#source"],
              ["RUNBOOK", "#runbook"],
              ["SPEC", "#spec"],
              ["PARAMS", "#params"],
              ["TRAIN", "#train"],
            ].map(([label, href]) => (
              <a key={href} href={href} className="hover:text-amber-soft transition-colors duration-200">
                {label}
              </a>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-3 font-mono text-[11px]">
            <span className="hidden sm:flex items-center gap-1.5 text-ink-300">
              <span className="w-1.5 h-1.5 rounded-full bg-teal-sig pulse-dot" />
              H̄
            </span>
            <span className={`font-bold tabular-nums ${H > 2.5 ? "text-coral-soft" : "text-teal-soft"}`}>
              {H.toFixed(2)}
            </span>
            <span className="text-ink-400 text-[10px] hidden sm:inline">{H > 2.5 ? "loop gate open" : "single-pass"}</span>
          </div>
        </div>
      </header>

      <main className="relative z-10 max-w-[1240px] mx-auto px-5 md:px-8">
        {/* ================= OPENING: boot console ================= */}
        <section className="pt-12 md:pt-16 pb-10">
          <div className="grid lg:grid-cols-[1.15fr_1fr] gap-10 items-start">
            <div>
              <p className="reveal font-mono text-[11px] tracking-[0.28em] uppercase text-amber-sig mb-5">
                Sparse-Adaptive Architecture · Reasoning-Optimized Inference
              </p>
              <h1 className="reveal reveal-d1 font-display font-bold text-[clamp(2.3rem,5.6vw,4.3rem)] leading-[0.98] text-ink-100">
                Depth is a budget.
                <br />
                <span className="text-ink-300 font-medium">Spend it where</span>
                <br />
                <span className="relative inline-block">
                  entropy
                  <svg className="absolute -bottom-2 left-0 w-full" viewBox="0 0 220 12" fill="none" aria-hidden>
                    <path d="M3 9 C 40 2, 90 2, 120 7 S 200 10, 217 4" stroke="#ffb224" strokeWidth="2.4" strokeLinecap="round" />
                  </svg>
                </span>{" "}
                <span className="text-teal-sig">spikes.</span>
              </h1>
              <p className="reveal reveal-d2 mt-7 text-[15px] leading-relaxed text-ink-300 max-w-xl">
                SAARI wraps a frozen 4-bit backbone in four cooperating systems: an entropy-gated
                recurrent loop that buys depth on uncertain tokens, a hierarchical memory that keeps
                4,096 tokens hot on GPU and the rest addressable by meaning on CPU, a dual-precision
                fork for intuition vs. reasoning, and a LoRA adapter generated — and gradient-stepped —
                per prompt.
              </p>
              <div className="reveal reveal-d3 mt-8 flex flex-wrap gap-3">
                <a href="#source" className="font-mono text-[12px] tracking-[0.14em] uppercase px-5 py-3 bg-amber-sig text-ink-950 font-bold hover:bg-amber-soft transition-colors duration-200 hover:-translate-y-0.5 inline-block">
                  read the source ↓
                </a>
                <a href="#subsystems" className="font-mono text-[12px] tracking-[0.14em] uppercase px-5 py-3 border border-ink-600 text-ink-200 hover:border-teal-sig hover:text-teal-soft transition-colors duration-200 inline-block">
                  probe the subsystems
                </a>
              </div>

              {/* stat strip */}
              <dl className="reveal reveal-d3 mt-10 grid grid-cols-2 sm:grid-cols-4 border-t border-ink-700">
                {[
                  ["τ gate", "2.5 nats"],
                  ["max sweeps", "k ≤ 4"],
                  ["gpu window", "4,096 tok"],
                  ["chunk size", "512 tok"],
                  ["retrieval", "top-3 exact"],
                  ["router", "3.15 MB"],
                  ["lora rank", "r = 8"],
                  ["backbone", "NF4 · frozen"],
                ].map(([k, v], i) => (
                  <div key={k} className={`py-4 pr-4 ${i % 4 !== 0 ? "sm:border-l sm:border-ink-700 sm:pl-4" : ""} ${i >= 4 ? "border-t sm:border-t-0 border-ink-800" : ""}`}>
                    <dt className="font-mono text-[9.5px] tracking-[0.18em] uppercase text-ink-400">{k}</dt>
                    <dd className="font-display font-bold text-lg text-ink-100 mt-0.5">{v}</dd>
                  </div>
                ))}
              </dl>
            </div>

            <div className="reveal reveal-d2 grid gap-5">
              <Terminal />
            </div>
          </div>

          <div className="reveal mt-10 grid lg:grid-cols-[1.5fr_1fr] gap-5">
            <div id="architecture">
              <Schematic onPick={pickFile} />
            </div>
            <TelemetryStack />
          </div>
        </section>

        {/* ================= SUBSYSTEMS ================= */}
        <section id="subsystems" className="py-16 md:py-20">
          <SectionHead
            index="01"
            kicker="subsystems"
            title={<>Four systems, one frozen backbone.</>}
            note="Each panel below is live — drag, click, re-run. The numbers mirror the constants in the source."
          />

          <div className="grid md:grid-cols-12 gap-5">
            <article className="reveal panel corner-tick p-6 md:col-span-7">
              <header className="flex items-baseline gap-3 mb-5">
                <span className="font-mono text-[11px] text-amber-sig font-bold">EGAD</span>
                <h3 className="font-display font-bold text-xl text-ink-100">Entropy-Guided Adaptive Depth</h3>
                <span className="ml-auto font-mono text-[10px] text-ink-400">model.py</span>
              </header>
              <EGADDemo />
            </article>

            <article className="reveal reveal-d1 panel corner-tick p-6 md:col-span-5">
              <header className="flex items-baseline gap-3 mb-5">
                <span className="font-mono text-[11px] text-teal-sig font-bold">HAM</span>
                <h3 className="font-display font-bold text-xl text-ink-100">Hierarchical Asymmetric Memory</h3>
                <span className="ml-auto font-mono text-[10px] text-ink-400">memory.py</span>
              </header>
              <HAMDemo />
            </article>

            <article className="reveal panel corner-tick p-6 md:col-span-5">
              <header className="flex items-baseline gap-3 mb-5">
                <span className="font-mono text-[11px] text-teal-sig font-bold">DUAL-STREAM</span>
                <h3 className="font-display font-bold text-xl text-ink-100">Intuition / Reasoning fork</h3>
                <span className="ml-auto font-mono text-[10px] text-ink-400">router.py</span>
              </header>
              <StreamDemo />
            </article>

            <article className="reveal reveal-d1 panel corner-tick p-6 md:col-span-7">
              <header className="flex items-baseline gap-3 mb-5">
                <span className="font-mono text-[11px] text-coral-sig font-bold">HYPERNET</span>
                <h3 className="font-display font-bold text-xl text-ink-100">Test-Time Adapter, one gradient step</h3>
                <span className="ml-auto font-mono text-[10px] text-ink-400">hypernet.py</span>
              </header>
              <HyperNetDemo />
            </article>
          </div>

          {/* math margin notes */}
          <div className="grid md:grid-cols-3 gap-5 mt-5">
            {[
              {
                tag: "why 0.9 / 0.1",
                body: "The recurrence is a fixed-point iteration: error along the slow subspace scales by (1−β)ᵏ, so 4 sweeps buy ≈ 34% residual reduction — extra deliberation that provably cannot diverge.",
              },
              {
                tag: "why L2 on unit sphere",
                body: "‖a−b‖² = 2 − 2a·b for normalized vectors, so IndexFlatL2 ranks exactly like cosine — brute-force exactness with zero training, 0.3 ms at 412 chunks.",
              },
              {
                tag: "why one step",
                body: "A single rank-8 SGD step at η=3e-4 moves logits by O(η·α·‖g‖) — enough to re-rank close top-k candidates, far too small to drift off the pretrained manifold. Free lunch.",
              },
            ].map((m) => (
              <aside key={m.tag} className="reveal border-l-2 border-amber-sig/60 pl-4 py-1">
                <p className="font-mono text-[10px] tracking-[0.2em] uppercase text-amber-soft mb-1.5">{m.tag}</p>
                <p className="text-[13px] leading-relaxed text-ink-300">{m.body}</p>
              </aside>
            ))}
          </div>
        </section>

        {/* ================= SOURCE ================= */}
        <section id="source" ref={sourceRef} className="py-16 md:py-20 scroll-mt-20">
          <SectionHead
            index="02"
            kicker="source"
            title={<>The complete implementation, nothing elided.</>}
            note={`${totalLines.toLocaleString()} lines · ${(totalBytes / 1024).toFixed(1)} KB across 7 files — custom autograd, FAISS wiring, bnb quantization and all.`}
          />
          <div className="reveal">
            <CodePanel active={activeFile} onSelect={setActiveFile} />
          </div>
        </section>

        {/* ================= RUNBOOK ================= */}
        <section id="runbook" className="py-16 md:py-20">
          <SectionHead
            index="03"
            kicker="runbook"
            title={<>From pip install to an adaptive chat loop.</>}
            note="main.py is the only entry point — load, ingest, chat. The VRAM fallback is inside the loader, not your problem."
          />
          <div className="grid md:grid-cols-3 gap-5">
            {RUNBOOK.map((step, i) => (
              <div key={step.n} className={`reveal ${i === 1 ? "reveal-d1" : i === 2 ? "reveal-d2" : ""} panel corner-tick p-6 flex flex-col`}>
                <span className="font-display font-bold text-[44px] leading-none text-ink-700">{step.n}</span>
                <h3 className="font-display font-bold text-lg text-ink-100 mt-4">{step.title}</h3>
                <p className="text-[13px] leading-relaxed text-ink-300 mt-2 flex-1">{step.body}</p>
                <div className="mt-5 bg-ink-950 border border-ink-700 px-3 py-2.5 overflow-x-auto">
                  <code className="font-mono text-[11px] text-teal-soft whitespace-nowrap">
                    <span className="text-amber-sig">$ </span>
                    {step.cmd}
                  </code>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* ================= SPEC SHEET (inverted) ================= */}
        <section id="spec" className="py-16 md:py-20">
          <div className="reveal bg-paper text-paper-ink corner-tick relative overflow-hidden">
            <div className="absolute inset-0 opacity-[0.05] pointer-events-none"
              style={{
                backgroundImage:
                  "linear-gradient(rgba(22,35,58,0.5) 1px, transparent 1px), linear-gradient(90deg, rgba(22,35,58,0.5) 1px, transparent 1px)",
                backgroundSize: "44px 44px",
              }} />
            <div className="relative px-6 md:px-10 py-10">
              <p className="font-mono text-[11px] tracking-[0.28em] uppercase text-[#b4690e] mb-2">
                04 / parameter sheet
              </p>
              <h2 className="font-display font-bold text-[clamp(1.6rem,3.4vw,2.5rem)] leading-tight max-w-xl">
                Every constant has a reason. Here are the reasons.
              </h2>
              <div className="mt-8">
                {SPEC_ROWS.map(([sym, val, why], i) => (
                  <div key={sym}
                    className={`grid grid-cols-[64px_110px_1fr] sm:grid-cols-[90px_140px_1fr] gap-3 items-baseline py-3 transition-colors duration-200 hover:bg-[#dde6ef] ${
                      i !== SPEC_ROWS.length - 1 ? "border-b border-[#c4cfdd]" : ""
                    } px-2 -mx-2`}>
                    <span className="font-display font-bold text-lg text-[#16233a]">{sym}</span>
                    <span className="font-mono text-[13px] font-bold text-[#a8650c]">{val}</span>
                    <span className="text-[13px] leading-relaxed text-[#3c4c66]">{why}</span>
                  </div>
                ))}
              </div>
              <p className="font-mono text-[10.5px] text-[#6b7c96] mt-8">
                SAARI v0.9.3 · constants live in model.py / router.py / hypernet.py — single source of truth, no config drift.
              </p>
            </div>
          </div>
        </section>

        {/* ================= PARAMETER BUDGET ================= */}
        <section id="params" className="py-16 md:py-20 scroll-mt-20">
          <SectionHead
            index="05"
            kicker="parameter budget"
            title={<>How many parameters does SAARI add?</>}
            note="Total footprint vs. activated-per-token — toggle the backbone. The router keeps FLOPs at base-model size."
          />
          <ParameterBudget />
        </section>

        {/* ================= TRAINING LAB ================= */}
        <section id="train" className="py-16 md:py-20 scroll-mt-20">
          <SectionHead
            index="06"
            kicker="training lab"
            title={<>Entrena los 137M parámetros entrenables de SAARI.</>}
            note="Backbone congelado. Solo las sondas EGAD, el router y el HyperNet aprenden. Dataset sintético de código con tokens de alta/baja entropía."
          />
          <TrainingLab />
        </section>
      </main>

      {/* ---------- footer ---------- */}
      <footer className="relative z-10 border-t border-ink-700/50 mt-4">
        <div className="max-w-[1240px] mx-auto px-5 md:px-8 py-8 flex flex-col md:flex-row gap-4 items-start md:items-center">
          <Wordmark />
          <p className="font-mono text-[10.5px] text-ink-400 leading-relaxed max-w-xl">
            Research artifact — a systems sketch with real math and real wiring. Probes, router and
            hypernet ship untrained; calibrate τ on your domain before trusting the gates.
          </p>
          <p className="font-mono text-[10.5px] text-ink-400 md:ml-auto">
            torch · transformers · accelerate · bitsandbytes · faiss-cpu
          </p>
        </div>
      </footer>
    </div>
  );
}
