import { useEffect, useRef, useState } from "react";

/* ================================================================
   Entropy waveform — scrolling canvas, τ threshold, coral excursions
   ================================================================ */
export function EntropyWave({ height = 132 }: { height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const N = 170;
    const data: number[] = [];
    for (let i = 0; i < N; i++) data.push(1.8 + Math.sin(i * 0.12) * 0.7);
    let t = Math.random() * 40;
    let raf = 0;

    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (canvas.width !== Math.round(w * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      t += 0.05;
      data.shift();
      let v =
        2.0 +
        Math.sin(t * 1.6) * 1.05 +
        Math.sin(t * 4.1) * 0.38 +
        (Math.random() - 0.5) * 0.34;
      if (Math.random() < 0.022) v += 1.5 + Math.random() * 1.5; // uncertainty spike
      data.push(Math.max(0.3, Math.min(6.6, v)));

      const y = (val: number) => h - 8 - (val / 7) * (h - 18);
      ctx.strokeStyle = "rgba(140,160,184,0.10)";
      ctx.lineWidth = 1;
      for (let g = 1; g <= 6; g++) {
        ctx.beginPath();
        ctx.moveTo(0, y(g));
        ctx.lineTo(w, y(g));
        ctx.stroke();
      }
      ctx.strokeStyle = "rgba(255,178,36,0.7)";
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(0, y(2.5));
      ctx.lineTo(w, y(2.5));
      ctx.stroke();
      ctx.setLineDash([]);

      for (let i = 1; i < N; i++) {
        const above = data[i] > 2.5;
        ctx.strokeStyle = above ? "#ff7a6b" : "#45d0c8";
        ctx.lineWidth = above ? 1.9 : 1.25;
        ctx.beginPath();
        ctx.moveTo(((i - 1) / (N - 1)) * w, y(data[i - 1]));
        ctx.lineTo((i / (N - 1)) * w, y(data[i]));
        ctx.stroke();
      }
      ctx.fillStyle = "rgba(255,178,36,0.95)";
      ctx.font = "10px JetBrains Mono, monospace";
      ctx.fillText("τ = 2.5 nats", w - 82, y(2.5) - 5);
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, []);
  return <canvas ref={ref} style={{ width: "100%", height }} />;
}

/* ================================================================
   Opening telemetry stack
   ================================================================ */
export function TelemetryStack() {
  const [gpu, setGpu] = useState(3187);
  const [cpu, setCpu] = useState(198432);
  const [split, setSplit] = useState(23);
  const [hist, setHist] = useState([71, 14, 8, 5, 2]);

  useEffect(() => {
    const id = setInterval(() => {
      setGpu((g) => Math.max(2300, Math.min(4096, g + Math.round((Math.random() - 0.44) * 190))));
      setCpu((c) => c + Math.floor(Math.random() * 420));
      setSplit((s) => Math.max(6, Math.min(58, s + (Math.random() - 0.5) * 8)));
      setHist((hh) => {
        const base = [71, 14, 8, 5, 2];
        return base.map((b, i) => Math.max(0, b + Math.round((Math.random() - 0.5) * (i + 2) * 2)));
      });
    }, 1100);
    return () => clearInterval(id);
  }, []);

  const maxH = Math.max(...hist, 1);

  return (
    <div className="panel corner-tick p-4 flex flex-col gap-4 h-full">
      <div>
        <p className="font-mono text-[10px] tracking-[0.2em] uppercase text-ink-400 mb-1.5">
          probe entropy H(p) · per forward
        </p>
        <EntropyWave />
      </div>

      <div>
        <div className="flex justify-between font-mono text-[10.5px] text-ink-300 mb-1">
          <span>GPU hot window</span>
          <span>
            <span className="text-ink-100">{gpu.toLocaleString()}</span> / 4,096 tok
          </span>
        </div>
        <div className="h-[7px] bg-ink-950 border border-ink-700 overflow-hidden">
          <div
            className="h-full transition-all duration-700 ease-out"
            style={{
              width: `${(gpu / 4096) * 100}%`,
              background: "linear-gradient(90deg, #45d0c8, #ffb224)",
            }}
          />
        </div>
        <p className="font-mono text-[10px] text-ink-400 mt-1">
          CPU cold archive · <span className="text-teal-soft">{cpu.toLocaleString()}</span> KV tokens pinned
        </p>
      </div>

      <div>
        <div className="flex justify-between font-mono text-[10.5px] text-ink-300 mb-1">
          <span>
            stream A <span className="text-teal-soft">int8</span>
          </span>
          <span>
            stream B <span className="text-amber-soft">fp16</span> · {split.toFixed(0)}%
          </span>
        </div>
        <div className="flex h-[7px] border border-ink-700 overflow-hidden">
          <div className="bg-teal-sig/70 transition-all duration-700" style={{ width: `${100 - split}%` }} />
          <div className="bg-amber-sig/80 transition-all duration-700" style={{ width: `${split}%` }} />
        </div>
      </div>

      <div>
        <p className="font-mono text-[10.5px] text-ink-300 mb-1.5">EGAD loop-depth histogram</p>
        <div className="flex items-end gap-1.5 h-[52px]">
          {hist.map((v, i) => (
            <div key={i} className="flex-1 flex flex-col items-center gap-1">
              <div
                className="w-full transition-all duration-700"
                style={{
                  height: `${(v / maxH) * 38 + 3}px`,
                  background: i === 0 ? "rgba(69,208,200,0.65)" : i >= 3 ? "rgba(255,122,107,0.75)" : "rgba(255,178,36,0.7)",
                }}
              />
              <span className="font-mono text-[9px] text-ink-400">{i}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ================================================================
   EGAD interactive demo
   ================================================================ */
export function EGADDemo() {
  const [H, setH] = useState(3.6);
  const loops = H <= 2.5 ? 0 : Math.min(4, 1 + Math.floor((H - 2.5) / 0.9));
  const contraction = Math.pow(0.9, loops);

  return (
    <div>
      <div className="flex items-baseline justify-between mb-2">
        <label className="font-mono text-[11px] text-ink-300 tracking-wider uppercase">
          probe entropy H(p)
        </label>
        <span className={`font-mono text-lg font-bold ${H > 2.5 ? "text-coral-soft" : "text-teal-soft"}`}>
          {H.toFixed(2)} <span className="text-[11px] font-normal text-ink-400">nats</span>
        </span>
      </div>
      <input type="range" min={0.4} max={6.9} step={0.05} value={H}
        onChange={(e) => setH(parseFloat(e.target.value))} className="w-full" />
      <div className="flex justify-between font-mono text-[9.5px] mt-1 text-ink-400">
        <span>0.4 · decided</span>
        <span className="text-amber-soft">τ = 2.5</span>
        <span>6.9 · max</span>
      </div>

      <div className={`mt-4 font-mono text-[11.5px] px-3 py-2 border ${
        loops === 0 ? "border-teal-sig/40 text-teal-soft bg-teal-sig/5" : "border-coral-sig/40 text-coral-soft bg-coral-sig/5"
      }`}>
        {loops === 0
          ? "gate closed → single pass, zero extra FLOPs"
          : "gate open → residual recurrence × " + loops + (loops > 1 ? " sweeps" : " sweep")}
      </div>

      <div className="grid grid-cols-4 gap-2 mt-4">
        {[0, 1, 2, 3].map((i) => {
          const active = i < loops;
          return (
            <div key={i}
              className={`border px-2 py-2.5 text-center transition-all duration-300 ${
                active ? "border-amber-sig/70 bg-amber-sig/10 shadow-[0_0_18px_-6px_rgba(255,178,36,0.5)]" : "border-ink-700 bg-ink-950/60"
              }`}
            >
              <p className={`font-mono text-[10px] tracking-wider ${active ? "text-amber-soft" : "text-ink-400"}`}>
                SWEEP {i + 1}
              </p>
              <p className={`font-mono text-sm mt-1 ${active ? "text-ink-100" : "text-ink-600"}`}>
                {active ? (0.9 ** (i + 1)).toFixed(3) : "· · ·"}
              </p>
              <p className="font-mono text-[8.5px] text-ink-400 mt-0.5">residual scale</p>
            </div>
          );
        })}
      </div>

      <div className="grid grid-cols-3 gap-2 mt-4 font-mono text-[11px]">
        <div className="border border-ink-700 px-3 py-2">
          <p className="text-ink-400 text-[9.5px] tracking-wider">RESIDUAL ‖e‖</p>
          <p className="text-ink-100 text-base">×{contraction.toFixed(3)}</p>
        </div>
        <div className="border border-ink-700 px-3 py-2">
          <p className="text-ink-400 text-[9.5px] tracking-wider">BLOCK COMPUTE</p>
          <p className="text-ink-100 text-base">×{1 + loops}</p>
        </div>
        <div className="border border-ink-700 px-3 py-2">
          <p className="text-ink-400 text-[9.5px] tracking-wider">SAVED TENSORS</p>
          <p className="text-teal-soft text-base">0</p>
        </div>
      </div>
      <p className="font-mono text-[11px] text-ink-400 mt-3 leading-relaxed">
        h ← 0.9·h + 0.1·f(h) · backward re-derives g<sub>t</sub> = 0.9·g<sub>t+1</sub> + 0.1·J<sup>T</sup>g — checkpointed, exact
      </p>
    </div>
  );
}

/* ================================================================
   HAM retrieval demo
   ================================================================ */
const FAKE_HITS = [
  { id: 137, dist: 0.418, src: "parser/ast_walk.py" },
  { id: 291, dist: 0.507, src: "runtime/kv_pool.rs" },
  { id: 64, dist: 0.633, src: "tests/test_entropy.py" },
];

export function HAMDemo() {
  const [phase, setPhase] = useState<"idle" | "flying" | "landed">("idle");
  const [gpu, setGpu] = useState(2560);
  const [evicted, setEvicted] = useState(0);
  const [pulls, setPulls] = useState(0);
  const timers = useRef<number[]>([]);

  useEffect(() => () => timers.current.forEach(clearTimeout), []);

  const retrieve = () => {
    if (phase !== "idle") return;
    setPhase("flying");
    timers.current.push(window.setTimeout(() => {
      setPhase("landed");
      setPulls((p) => p + 1);
      setGpu((g) => {
        const next = g + 1536;
        if (next > 4096) {
          setEvicted((e) => e + (next - 4096));
          return 4096;
        }
        return next;
      });
      timers.current.push(window.setTimeout(() => {
        setPhase("idle");
        setGpu((g) => Math.max(2300, g - 900));
      }, 2600));
    }, 1050));
  };

  return (
    <div className="font-mono text-[11px]">
      <div className="border border-ink-700 bg-ink-950/60 px-3 py-2.5">
        <div className="flex justify-between text-ink-300">
          <span className="tracking-wider text-[9.5px]">TIER 0 · GPU WINDOW</span>
          <span className="text-ink-100">{gpu.toLocaleString()} / 4,096</span>
        </div>
        <div className="h-[6px] bg-ink-900 border border-ink-700 mt-1.5 overflow-hidden">
          <div className="h-full bg-amber-sig/80 transition-all duration-700" style={{ width: `${(gpu / 4096) * 100}%` }} />
        </div>
        <div className="flex gap-1.5 mt-2 min-h-[26px] flex-wrap">
          {phase === "landed" &&
            FAKE_HITS.map((c, i) => (
              <span key={pulls + "-" + i}
                className="px-1.5 py-0.5 border border-amber-sig/60 text-amber-soft bg-amber-sig/10 text-[10px]"
                style={{ animation: "ham-in 0.45s ease-out both", animationDelay: `${i * 0.12}s` }}>
                #{c.id}
              </span>
            ))}
          {phase !== "landed" && <span className="text-ink-600 text-[10px] py-0.5">recency window …</span>}
        </div>
      </div>

      <div className="relative h-[54px] flex items-center justify-center">
        <div className="w-px h-full bg-ink-700 relative overflow-visible">
          <div className="absolute left-1/2 -translate-x-1/2 w-[7px] h-[7px] rounded-full bg-amber-sig shadow-[0_0_10px_rgba(255,178,36,0.9)] transition-all duration-1000 ease-in-out"
            style={{ top: phase === "flying" ? "2%" : "88%" , opacity: phase === "idle" ? 0.25 : 1}} />
        </div>
        <span className="absolute right-6 text-[9.5px] tracking-wider text-ink-400">
          {phase === "flying" ? <span className="text-amber-soft">DMA · pinned · non_blocking</span> : "prepend top-3 ↑"}
        </span>
      </div>

      <div className="border border-ink-700 bg-ink-950/60 px-3 py-2.5">
        <div className="flex justify-between text-ink-300">
          <span className="tracking-wider text-[9.5px]">TIER 2 · FAISS IndexFlatL2</span>
          <span className="text-teal-soft">412 chunks · d=4096</span>
        </div>
        <div className="flex gap-1.5 mt-2 flex-wrap">
          {FAKE_HITS.map((c) => (
            <span key={c.id} className={`px-1.5 py-0.5 border text-[10px] transition-all duration-300 ${
              phase === "landed" ? "border-ink-700 text-ink-600" : "border-teal-sig/50 text-teal-soft"
            }`}>
              #{c.id} d={c.dist.toFixed(2)}
            </span>
          ))}
        </div>
      </div>

      <button onClick={retrieve} disabled={phase !== "idle"}
        className={`mt-3 w-full py-2.5 border text-[11px] tracking-[0.15em] uppercase transition-all duration-200 ${
          phase === "idle"
            ? "border-teal-sig/60 text-teal-soft hover:bg-teal-sig/10 hover:border-teal-sig"
            : "border-ink-700 text-ink-600 cursor-wait"
        }`}>
        {phase === "flying" ? "retrieving…" : phase === "landed" ? "chunks prepended" : "query → retrieve top-3"}
      </button>
      <p className="text-ink-400 text-[10px] mt-2 leading-relaxed">
        3 × 512 tok prepended · window slides, evicted {evicted.toLocaleString()} tok stay alive on CPU
      </p>
    </div>
  );
}

/* ================================================================
   Dual-stream routing demo
   ================================================================ */
function sigmoid(x: number) {
  return 1 / (1 + Math.exp(-x));
}

export function StreamDemo() {
  const [H, setH] = useState(3.1);
  const [seed, setSeed] = useState(1);
  const pB = sigmoid(1.4 * (H - 2.5));

  const tokens = Array.from({ length: 14 }, (_, i) => {
    const r = Math.abs(Math.sin(seed * 97.3 + i * 13.7));
    return { tok: ["def", "the", "∇", "if", "λx", "return", "0x2f", "impl", "=>", "ctx", "kv", "attn", "tok", "β"][i], e: H + (r - 0.5) * 2.6 };
  });
  const nB = tokens.filter((t) => t.e > 2.5).length;

  return (
    <div>
      <div className="flex items-baseline justify-between mb-2">
        <label className="font-mono text-[11px] text-ink-300 tracking-wider uppercase">token entropy</label>
        <span className="font-mono text-lg font-bold text-ink-100">
          {H.toFixed(2)} <span className="text-[11px] font-normal text-ink-400">nats</span>
        </span>
      </div>
      <input type="range" min={0.4} max={6.4} step={0.05} value={H}
        onChange={(e) => setH(parseFloat(e.target.value))} className="w-full" />

      <div className="mt-4">
        <div className="flex justify-between font-mono text-[10.5px] mb-1">
          <span className="text-teal-soft">p(stream A · int8) {(100 - pB * 100).toFixed(0)}%</span>
          <span className="text-amber-soft">p(stream B · fp16) {(pB * 100).toFixed(0)}%</span>
        </div>
        <div className="flex h-[9px] border border-ink-700 overflow-hidden">
          <div className="bg-teal-sig/70 transition-all duration-300" style={{ width: `${(1 - pB) * 100}%` }} />
          <div className="bg-amber-sig/85 transition-all duration-300" style={{ width: `${pB * 100}%` }} />
        </div>
        <p className="font-mono text-[10px] text-ink-400 mt-1.5">
          σ( z(x) + 1.4·(H − τ) ) · log-odds fusion of learned route + entropic prior
        </p>
      </div>

      <div className="flex flex-wrap gap-1.5 mt-4 min-h-[60px]">
        {tokens.map((t, i) => {
          const b = t.e > 2.5;
          return (
            <span key={seed + "-" + i}
              className={`px-2 py-1 border font-mono text-[11px] transition-all duration-300 ${
                b ? "border-amber-sig/70 text-amber-soft bg-amber-sig/10" : "border-teal-sig/40 text-teal-soft bg-teal-sig/5"
              }`}>
              {t.tok}<span className="text-[8.5px] opacity-70 ml-1">{t.e.toFixed(1)}</span>
            </span>
          );
        })}
      </div>
      <div className="flex items-center justify-between mt-3">
        <p className="font-mono text-[10.5px] text-ink-300">
          routed: <span className="text-teal-soft">{14 - nB} → A</span> · <span className="text-amber-soft">{nB} → B</span>
        </p>
        <button onClick={() => setSeed((s) => s + 1)}
          className="font-mono text-[10px] tracking-wider uppercase px-3 py-1.5 border border-ink-600 text-ink-200 hover:border-amber-sig/70 hover:text-amber-soft transition-colors">
          ↻ re-tokenize
        </button>
      </div>
    </div>
  );
}

/* ================================================================
   HyperNet one-step demo
   ================================================================ */
export function HyperNetDemo() {
  const [ran, setRan] = useState(false);
  const [runId, setRunId] = useState(0);

  const pts: string[] = [];
  for (let i = 0; i <= 24; i++) {
    const L = 0.27 + 0.155 * Math.exp(-i / 3.1) + 0.012 * Math.sin(i * 2.2);
    pts.push(`${(i / 24) * 300 + 8},${108 - L * 210}`);
  }
  const path = "M" + pts.join(" L");

  return (
    <div>
      <div className="border border-ink-700 bg-ink-950/70 p-3">
        <svg viewBox="0 0 320 120" className="w-full">
          {[0.2, 0.3, 0.4].map((g) => (
            <line key={g} x1="8" x2="312" y1={108 - g * 210} y2={108 - g * 210}
              stroke="rgba(140,160,184,0.13)" strokeWidth="1" />
          ))}
          <path d={path} fill="none" stroke="rgba(140,160,184,0.3)" strokeWidth="1.4" strokeDasharray="3 4" />
          <path key={runId} d={path} fill="none" stroke="#ffb224" strokeWidth="2"
            pathLength={1} strokeDasharray="1"
            strokeDashoffset={ran ? 0 : 1}
            style={{ transition: ran ? "stroke-dashoffset 1.5s cubic-bezier(0.4,0,0.2,1)" : "none" }} />
          <circle cx="8" cy={108 - 0.425 * 210} r="4" fill="#ff7a6b" />
          <circle cx="308" cy={108 - 0.283 * 210} r="4" fill="#45d0c8"
            opacity={ran ? 1 : 0.15} style={{ transition: "opacity 0.4s ease 1.3s" }} />
          <text x="16" y={108 - 0.425 * 210 - 8} fill="#ff9d8f" fontSize="9" fontFamily="JetBrains Mono">L₀ = 0.425</text>
          <text x="230" y={108 - 0.283 * 210 - 8} fill="#8fe8e2" fontSize="9" fontFamily="JetBrains Mono">L₁ = 0.283</text>
        </svg>
        <p className="font-mono text-[10px] text-ink-400 mt-1">
          pseudo-loss · latent rollout (3 steps) vs HAM grounding target
        </p>
      </div>

      <div className="grid grid-cols-4 gap-2 mt-3 font-mono text-[11px]">
        {[
          ["RANK r", "8"],
          ["ALPHA α", "0.5"],
          ["STEP η", "3e-4"],
          ["ΔL", ran ? "−0.142" : "—"],
        ].map(([k, v]) => (
          <div key={k} className="border border-ink-700 px-2 py-2 text-center">
            <p className="text-ink-400 text-[9px] tracking-wider">{k}</p>
            <p className={`text-sm mt-0.5 ${ran && k === "ΔL" ? "text-teal-soft" : "text-ink-100"}`}>{v}</p>
          </div>
        ))}
      </div>

      <button
        onClick={() => {
          setRan(false);
          setRunId((r) => r + 1);
          requestAnimationFrame(() => requestAnimationFrame(() => setRan(true)));
        }}
        className="mt-3 w-full py-2.5 border border-amber-sig/60 text-amber-soft font-mono text-[11px] tracking-[0.15em] uppercase hover:bg-amber-sig/10 hover:border-amber-sig transition-all duration-200">
        {ran ? "↻ re-run the single SGD step" : "▶ simulate answer → 1 grad step"}
      </button>
      <p className="font-mono text-[10.5px] text-ink-400 mt-2 leading-relaxed">
        ΔW = α·B·A generated per prompt · B zero-init ⇒ identity at start · weights discarded after decode
      </p>
    </div>
  );
}
