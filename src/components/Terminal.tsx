import { useEffect, useRef, useState } from "react";

interface Line {
  kind: "cmd" | "info" | "ok" | "warn";
  text: string;
}

const BOOT: Line[] = [
  { kind: "cmd", text: "saari run --model mistralai/Mistral-7B-Instruct-v0.3 --quant nf4" },
  { kind: "info", text: "[saari] probing CUDA devices .............. 1 × A100-SXM4-80GB" },
  { kind: "ok", text: "[saari] backbone in 4-bit (nf4, 2×quant) .. ok — 4.31 GB VRAM" },
  { kind: "info", text: "[saari] freezing backbone ................. 7.25B params → requires_grad=False" },
  { kind: "ok", text: "[saari] EGAD loop gates armed ............. 32/32 blocks · τ=2.5 · k≤4" },
  { kind: "ok", text: "[saari] dual-stream fork (layers 10–20) ... A:int8 · B:fp16 · router 3.15 MB" },
  { kind: "info", text: "[saari] HAM :: FAISS IndexFlatL2 d=4096 · chunk 512 tok · top-3" },
  { kind: "ok", text: "[saari] ingesting codebase ................ 412 chunks → index ntotal=412" },
  { kind: "info", text: "[saari] hypernet standing by .............. r=8 · α=0.5 · 1-step SGD η=3e-4" },
  { kind: "warn", text: "[saari] VRAM fallback armed ............... device_map=auto + offload folder" },
  { kind: "ok", text: "saari> ready — GPU window 3,187/4,096 tokens" },
];

const KIND_STYLE: Record<Line["kind"], string> = {
  cmd: "text-ink-100",
  info: "text-ink-300",
  ok: "text-teal-soft",
  warn: "text-amber-soft",
};

export default function Terminal() {
  const [progress, setProgress] = useState({ line: 0, char: 0 });
  const [ticker, setTicker] = useState({ h: 2.31, b: 23, cpu: 18432 });
  const done = progress.line >= BOOT.length;
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (done) return;
    const cur = BOOT[progress.line];
    let delay: number;
    if (cur.kind === "cmd") {
      delay = 26;
      if (progress.char >= cur.text.length) delay = 420;
    } else {
      delay = 300 + Math.random() * 260;
    }
    const t = setTimeout(() => {
      setProgress((p) => {
        const c = BOOT[p.line];
        if (c.kind === "cmd" && p.char < c.text.length) return { ...p, char: p.char + 2 };
        return { line: p.line + 1, char: 0 };
      });
    }, delay);
    return () => clearTimeout(t);
  }, [progress, done]);

  useEffect(() => {
    const id = setInterval(() => {
      setTicker((t) => ({
        h: Math.max(0.6, Math.min(5.6, t.h + (Math.random() - 0.48) * 0.5)),
        b: Math.max(6, Math.min(58, t.b + (Math.random() - 0.5) * 7)),
        cpu: t.cpu + Math.floor(Math.random() * 380),
      }));
    }, 900);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [progress]);

  return (
    <div className="panel corner-tick flex flex-col h-full min-h-[380px]">
      <div className="flex items-center gap-2 px-4 py-2.5 border-b border-ink-700/60 bg-ink-900/70">
        <span className="w-2.5 h-2.5 rounded-full bg-coral-sig/80" />
        <span className="w-2.5 h-2.5 rounded-full bg-amber-sig/80" />
        <span className="w-2.5 h-2.5 rounded-full bg-teal-sig/80" />
        <span className="ml-3 font-mono text-[11px] text-ink-400 tracking-wider">
          saari — boot sequence · tty1
        </span>
        <span className="ml-auto flex items-center gap-1.5 font-mono text-[10px] text-teal-soft">
          <span className="w-1.5 h-1.5 rounded-full bg-teal-sig pulse-dot" />
          LIVE
        </span>
      </div>

      <div ref={scrollRef} className="flex-1 overflow-y-auto px-4 py-3 font-mono text-[12px] leading-[1.75] max-h-[340px]">
        {BOOT.slice(0, Math.min(progress.line + 1, BOOT.length)).map((l, i) => {
          const isTyping = i === progress.line && l.kind === "cmd";
          const text = isTyping ? l.text.slice(0, progress.char) : l.text;
          return (
            <div key={i} className={KIND_STYLE[l.kind]}>
              {l.kind === "cmd" && <span className="text-amber-sig">λ&nbsp;</span>}
              {l.kind === "ok" && <span className="text-teal-sig mr-1.5">✓</span>}
              {l.kind === "warn" && <span className="text-amber-sig mr-1.5">!</span>}
              {text}
              {isTyping && <span className="blink text-amber-sig">▊</span>}
            </div>
          );
        })}
        {done && (
          <div className="text-ink-100">
            <span className="text-amber-sig">λ&nbsp;</span>
            <span className="blink">▊</span>
          </div>
        )}
      </div>

      <div className="border-t border-ink-700/60 px-4 py-2.5 flex flex-wrap gap-x-5 gap-y-1 font-mono text-[10.5px] text-ink-300 bg-ink-900/50">
        <span>
          H̄ <span className={ticker.h > 2.5 ? "text-coral-soft" : "text-teal-soft"}>{ticker.h.toFixed(2)}</span> nats
        </span>
        <span>
          stream B <span className="text-amber-soft">{ticker.b.toFixed(0)}%</span>
        </span>
        <span>
          cpu kv <span className="text-ink-100">{ticker.cpu.toLocaleString()}</span> tok
        </span>
        <span className="ml-auto text-ink-400">
          gate {ticker.h > 2.5 ? "LOOPING" : "single-pass"}
        </span>
      </div>
    </div>
  );
}
