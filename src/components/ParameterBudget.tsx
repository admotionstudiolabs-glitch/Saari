import { useEffect, useRef, useState } from "react";

/* ------------------------------------------------------------------ */
/*  Parameter accounting for the SAARI framework.                      */
/*                                                                     */
/*  Per-layer math (both backbones share d=4096, i=14336, 32 layers):  */
/*    attention  q,k,v,o (GQA-8)      =  41.94 M                       */
/*    mlp        gate,up,down         = 176.16 M                       */
/*    => one decoder layer            ~= 218.1 M                       */
/*    dual-stream section (L10-20)    = 11 x 218.1 M = 2399.2 M/each   */
/* ------------------------------------------------------------------ */

type Row = {
  key: string;
  label: string;
  sub: string;
  precision: string;
  bytesPerParam: number;
  paramsM: number;
  color: string;
  note: string;
  ephemeral?: boolean;
};

type ModelDef = {
  id: string;
  name: string;
  arch: string;
  baseB: number;
  rows: Row[];
};

const MODELS: ModelDef[] = [
  {
    id: "llama",
    name: "Llama-3-8B",
    arch: "d=4096 · i=14336 · 32L · GQA-8 · V=128,256 · untied lm_head",
    baseB: 8.03,
    rows: [
      {
        key: "frozen",
        label: "Frozen backbone",
        sub: "layers 0–9 & 21–31 · embed + lm_head",
        precision: "NF4",
        bytesPerParam: 0.5,
        paramsM: 5630.9,
        color: "#5b7191",
        note: "loaded 4-bit, weights never trained",
      },
      {
        key: "streamA",
        label: "Stream A · Intuition",
        sub: "layers 10–20, full block",
        precision: "INT8",
        bytesPerParam: 1,
        paramsM: 2399.2,
        color: "#45d0c8",
        note: "bitsandbytes 8-bit, low-entropy tokens",
      },
      {
        key: "streamB",
        label: "Stream B · Reasoning",
        sub: "layers 10–20, full block",
        precision: "fp16",
        bytesPerParam: 2,
        paramsM: 2399.2,
        color: "#ffb224",
        note: "full precision, high-entropy tokens",
      },
      {
        key: "probe",
        label: "EGAD entropy probes",
        sub: "32 × rank-512 bottleneck",
        precision: "bf16",
        bytesPerParam: 2,
        paramsM: 134.2,
        color: "#8fa8c8",
        note: "loop-gate logits per layer",
      },
      {
        key: "router",
        label: "Stream router",
        sub: "4096 → 384 → 2 MLP",
        precision: "fp16",
        bytesPerParam: 2,
        paramsM: 1.57,
        color: "#ff7a6b",
        note: "hard MoE-style gate, 3.15 MB",
      },
      {
        key: "lora",
        label: "HyperNet LoRA",
        sub: "rank-8 on q,v of Stream B",
        precision: "fp16",
        bytesPerParam: 2,
        paramsM: 1.44,
        color: "#ffa69b",
        note: "generated per prompt — ephemeral",
        ephemeral: true,
      },
    ],
  },
  {
    id: "mistral",
    name: "Mistral-7B",
    arch: "d=4096 · i=14336 · 32L · GQA-8 · V=32,000 · tied lm_head",
    baseB: 7.24,
    rows: [
      {
        key: "frozen",
        label: "Frozen backbone",
        sub: "layers 0–9 & 21–31 · tied embed",
        precision: "NF4",
        bytesPerParam: 0.5,
        paramsM: 4711.4,
        color: "#5b7191",
        note: "loaded 4-bit, weights never trained",
      },
      {
        key: "streamA",
        label: "Stream A · Intuition",
        sub: "layers 10–20, full block",
        precision: "INT8",
        bytesPerParam: 1,
        paramsM: 2399.2,
        color: "#45d0c8",
        note: "bitsandbytes 8-bit, low-entropy tokens",
      },
      {
        key: "streamB",
        label: "Stream B · Reasoning",
        sub: "layers 10–20, full block",
        precision: "fp16",
        bytesPerParam: 2,
        paramsM: 2399.2,
        color: "#ffb224",
        note: "full precision, high-entropy tokens",
      },
      {
        key: "probe",
        label: "EGAD entropy probes",
        sub: "32 × rank-512 bottleneck",
        precision: "bf16",
        bytesPerParam: 2,
        paramsM: 134.2,
        color: "#8fa8c8",
        note: "loop-gate logits per layer",
      },
      {
        key: "router",
        label: "Stream router",
        sub: "4096 → 384 → 2 MLP",
        precision: "fp16",
        bytesPerParam: 2,
        paramsM: 1.57,
        color: "#ff7a6b",
        note: "hard MoE-style gate, 3.15 MB",
      },
      {
        key: "lora",
        label: "HyperNet LoRA",
        sub: "rank-8 on q,v of Stream B",
        precision: "fp16",
        bytesPerParam: 2,
        paramsM: 1.44,
        color: "#ffa69b",
        note: "generated per prompt — ephemeral",
        ephemeral: true,
      },
    ],
  },
];

/* count-up so the big numbers feel alive when the model toggles */
function useCountUp(target: number, duration = 650) {
  const [val, setVal] = useState(target);
  const fromRef = useRef(target);
  const rafRef = useRef<number>(0);

  useEffect(() => {
    const from = fromRef.current;
    const start = performance.now();
    cancelAnimationFrame(rafRef.current);
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      setVal(from + (target - from) * eased);
      if (t < 1) rafRef.current = requestAnimationFrame(tick);
      else fromRef.current = target;
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafRef.current);
  }, [target, duration]);

  return val;
}

function fmtParams(m: number) {
  return m >= 1000 ? `${(m / 1000).toFixed(2)} B` : `${m.toFixed(1)} M`;
}
function fmtBytes(m: number, bpp: number) {
  const gb = (m * bpp) / 1000;
  return gb >= 1 ? `${gb.toFixed(2)} GB` : `${(gb * 1024).toFixed(1)} MB`;
}

export default function ParameterBudget() {
  const [modelId, setModelId] = useState("llama");
  const [hoverKey, setHoverKey] = useState<string | null>(null);
  const model = MODELS.find((m) => m.id === modelId)!;

  const totalM = model.rows.reduce((s, r) => s + r.paramsM, 0);
  const activatedM = model.rows
    .filter((r) => r.key !== "streamA" && !r.ephemeral) // one stream, drop ephemeral LoRA
    .reduce((s, r) => s + r.paramsM, 0);
  const memGB = model.rows.reduce((s, r) => s + (r.paramsM * r.bytesPerParam) / 1000, 0);
  const deltaPct = ((totalM / 1000 - model.baseB) / model.baseB) * 100;

  const total = useCountUp(totalM / 1000);
  const activated = useCountUp(activatedM / 1000);
  const mem = useCountUp(memGB);

  /* cumulative bar geometry */
  let acc = 0;
  const segments = model.rows.map((r) => {
    const left = (acc / totalM) * 100;
    acc += r.paramsM;
    return { ...r, left, width: (r.paramsM / totalM) * 100 };
  });

  return (
    <div className="reveal panel corner-tick p-6 md:p-8">
      {/* header + model toggle */}
      <div className="flex flex-wrap items-center gap-4 mb-8">
        <div>
          <p className="font-mono text-[10.5px] tracking-[0.22em] uppercase text-amber-sig mb-1">
            parameter budget
          </p>
          <h3 className="font-display font-bold text-2xl text-ink-100">
            What does SAARI actually cost?
          </h3>
        </div>
        <div className="ml-auto flex border border-ink-600 divide-x divide-ink-600">
          {MODELS.map((m) => (
            <button
              key={m.id}
              onClick={() => setModelId(m.id)}
              className={`px-4 py-2 font-mono text-[11px] tracking-wider transition-colors duration-200 ${
                m.id === modelId
                  ? "bg-amber-sig text-ink-950 font-bold"
                  : "text-ink-300 hover:text-amber-soft hover:bg-ink-800"
              }`}
            >
              {m.name}
            </button>
          ))}
        </div>
      </div>

      <p className="font-mono text-[10.5px] text-ink-400 mb-7">{model.arch}</p>

      {/* big numbers */}
      <div className="grid sm:grid-cols-3 gap-5 mb-9">
        <div className="border-l-2 border-amber-sig pl-4">
          <p className="font-mono text-[10px] tracking-[0.2em] uppercase text-ink-400 mb-1">
            total parameters
          </p>
          <p className="font-display font-bold text-[clamp(2rem,4vw,3rem)] leading-none text-ink-100 tabular-nums">
            {total.toFixed(2)}
            <span className="text-xl text-amber-sig ml-1">B</span>
          </p>
          <p className="font-mono text-[10.5px] text-amber-soft mt-2">
            +{deltaPct.toFixed(0)}% vs {model.baseB.toFixed(2)} B base
          </p>
        </div>
        <div className="border-l-2 border-teal-sig pl-4">
          <p className="font-mono text-[10px] tracking-[0.2em] uppercase text-ink-400 mb-1">
            activated per token
          </p>
          <p className="font-display font-bold text-[clamp(2rem,4vw,3rem)] leading-none text-teal-soft tabular-nums">
            {activated.toFixed(2)}
            <span className="text-xl text-teal-sig ml-1">B</span>
          </p>
          <p className="font-mono text-[10.5px] text-teal-sig mt-2">
            ≈ base model — router picks one stream
          </p>
        </div>
        <div className="border-l-2 border-coral-sig pl-4">
          <p className="font-mono text-[10px] tracking-[0.2em] uppercase text-ink-400 mb-1">
            gpu footprint (weights)
          </p>
          <p className="font-display font-bold text-[clamp(2rem,4vw,3rem)] leading-none text-coral-soft tabular-nums">
            {mem.toFixed(1)}
            <span className="text-xl text-coral-sig ml-1">GB</span>
          </p>
          <p className="font-mono text-[10.5px] text-coral-sig mt-2">
            mixed precision · KV offloaded to CPU
          </p>
        </div>
      </div>

      {/* stacked distribution bar */}
      <div className="mb-3">
        <div
          className="relative h-9 flex overflow-hidden border border-ink-600"
          onMouseLeave={() => setHoverKey(null)}
        >
          {segments.map((s) => (
            <button
              key={s.key}
              onMouseEnter={() => setHoverKey(s.key)}
              onClick={() => setHoverKey(hoverKey === s.key ? null : s.key)}
              className="h-full transition-all duration-500 ease-out focus:outline-none"
              style={{
                width: `${s.width}%`,
                background: s.color,
                opacity: hoverKey === null || hoverKey === s.key ? 1 : 0.25,
              }}
              aria-label={`${s.label}: ${fmtParams(s.paramsM)}`}
            />
          ))}
        </div>
      </div>

      {/* legend */}
      <div className="flex flex-wrap gap-x-5 gap-y-2 mb-8">
        {model.rows.map((r) => (
          <button
            key={r.key}
            onMouseEnter={() => setHoverKey(r.key)}
            onMouseLeave={() => setHoverKey(null)}
            className={`flex items-center gap-2 font-mono text-[10.5px] transition-opacity duration-200 ${
              hoverKey !== null && hoverKey !== r.key ? "opacity-30" : "opacity-100"
            }`}
          >
            <span className="w-2.5 h-2.5 inline-block" style={{ background: r.color }} />
            <span className="text-ink-300">{r.label}</span>
            <span className="text-ink-100 font-bold tabular-nums">{fmtParams(r.paramsM)}</span>
          </button>
        ))}
      </div>

      {/* ledger */}
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse min-w-[640px]">
          <thead>
            <tr className="font-mono text-[9.5px] tracking-[0.18em] uppercase text-ink-400 border-b border-ink-600">
              <th className="py-2 pr-4 font-medium">component</th>
              <th className="py-2 pr-4 font-medium">precision</th>
              <th className="py-2 pr-4 font-medium text-right">params</th>
              <th className="py-2 pr-4 font-medium text-right">size</th>
              <th className="py-2 font-medium">note</th>
            </tr>
          </thead>
          <tbody>
            {model.rows.map((r) => (
              <tr
                key={r.key}
                onMouseEnter={() => setHoverKey(r.key)}
                onMouseLeave={() => setHoverKey(null)}
                className={`border-b border-ink-800 transition-colors duration-150 ${
                  hoverKey === r.key ? "bg-ink-850" : ""
                }`}
              >
                <td className="py-2.5 pr-4">
                  <span className="flex items-center gap-2">
                    <span className="w-2 h-2 inline-block" style={{ background: r.color }} />
                    <span className="text-[13px] font-semibold text-ink-100">{r.label}</span>
                  </span>
                  <span className="block text-[10.5px] text-ink-400 mt-0.5 ml-4">{r.sub}</span>
                </td>
                <td className="py-2.5 pr-4">
                  <span className="font-mono text-[10.5px] text-teal-soft border border-teal-sig/40 px-1.5 py-0.5">
                    {r.precision}
                  </span>
                </td>
                <td className="py-2.5 pr-4 text-right font-mono text-[12.5px] text-ink-100 tabular-nums">
                  {fmtParams(r.paramsM)}
                </td>
                <td className="py-2.5 pr-4 text-right font-mono text-[12.5px] text-amber-soft tabular-nums">
                  {fmtBytes(r.paramsM, r.bytesPerParam)}
                </td>
                <td className="py-2.5 text-[11.5px] text-ink-300">{r.note}</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr className="font-mono text-[12px]">
              <td className="py-3 pr-4 text-ink-100 font-bold">Total</td>
              <td className="py-3 pr-4 text-ink-400">mixed</td>
              <td className="py-3 pr-4 text-right text-ink-100 font-bold tabular-nums">
                {fmtParams(totalM)}
              </td>
              <td className="py-3 pr-4 text-right text-amber-soft font-bold tabular-nums">
                {memGB.toFixed(2)} GB
              </td>
              <td className="py-3 text-ink-300">
                activated ≈ <span className="text-teal-soft font-bold">{fmtParams(activatedM)}</span> per token
              </td>
            </tr>
          </tfoot>
        </table>
      </div>

      {/* the punchline */}
      <div className="mt-7 border border-amber-sig/40 bg-amber-sig/5 px-5 py-4">
        <p className="font-mono text-[10px] tracking-[0.2em] uppercase text-amber-soft mb-1.5">
          the punchline
        </p>
        <p className="text-[13.5px] leading-relaxed text-ink-200">
          Layers 10–20 are <strong className="text-ink-100">duplicated</strong> into two precision
          streams, so the parameter <em>footprint</em> grows ~{deltaPct.toFixed(0)}% over the base
          model. But the router makes a <strong className="text-teal-soft">hard per-token choice</strong>{" "}
          between them — exactly one stream fires per token — so the{" "}
          <strong className="text-teal-soft">activated compute stays ≈ the base model</strong>. You pay
          MoE-style memory, not MoE-style FLOPs.
        </p>
      </div>
    </div>
  );
}
