interface Node {
  x: number;
  y: number;
  w: number;
  label: string;
  sub: string;
  file: string;
  tone: "amber" | "teal" | "coral" | "ink";
}

const NODES: Node[] = [
  { x: 10, y: 52, w: 118, label: "PROMPT", sub: "tokenize", file: "main.py", tone: "ink" },
  { x: 168, y: 52, w: 138, label: "HAM RETRIEVE", sub: "top-3 · L2 exact", file: "memory.py", tone: "teal" },
  { x: 346, y: 52, w: 138, label: "EGAD 0–9", sub: "loop gate τ=2.5", file: "model.py", tone: "amber" },
  { x: 548, y: 8, w: 128, label: "STREAM A", sub: "int8 · intuition", file: "router.py", tone: "teal" },
  { x: 548, y: 96, w: 128, label: "STREAM B", sub: "fp16 · reasoning", file: "router.py", tone: "amber" },
  { x: 736, y: 52, w: 128, label: "HYPERNET", sub: "ΔW = α·BA · 1 step", file: "hypernet.py", tone: "coral" },
  { x: 906, y: 52, w: 86, label: "DECODE", sub: "≤ 256 tok", file: "main.py", tone: "ink" },
];

const TONE_STROKE: Record<Node["tone"], string> = {
  amber: "#ffb224",
  teal: "#45d0c8",
  coral: "#ff7a6b",
  ink: "#64789a",
};

interface Props {
  onPick: (file: string) => void;
}

export default function Schematic({ onPick }: Props) {
  return (
    <div className="panel corner-tick px-3 pt-4 pb-2">
      <div className="flex items-center justify-between px-2 mb-1">
        <p className="font-mono text-[10px] tracking-[0.22em] uppercase text-ink-400">
          inference pipeline · one turn
        </p>
        <p className="font-mono text-[10px] text-ink-400 hidden sm:block">
          click a stage → jump to source
        </p>
      </div>
      <svg viewBox="0 -14 1000 164" className="w-full" role="img" aria-label="SAARI inference pipeline">
        <defs>
          <path id="flow-main-1" d="M128 75 L168 75" />
          <path id="flow-main-2" d="M306 75 L346 75" />
          <path id="flow-fork-a" d="M484 75 C 520 75 516 31 548 31" />
          <path id="flow-fork-b" d="M484 75 C 520 75 516 119 548 119" />
          <path id="flow-merge-a" d="M676 31 C 708 31 704 75 736 75" />
          <path id="flow-merge-b" d="M676 119 C 708 119 704 75 736 75" />
          <path id="flow-out" d="M864 75 L906 75" />
        </defs>

        {[
          "flow-main-1", "flow-main-2", "flow-fork-a", "flow-fork-b",
          "flow-merge-a", "flow-merge-b", "flow-out",
        ].map((id) => (
          <use key={id} href={"#" + id} className="flow-dash" stroke="rgba(140,160,184,0.45)" strokeWidth="1.4" fill="none" />
        ))}

        {/* traveling packets */}
        {[
          { p: "flow-main-1", c: "#e6edf7", d: "2.6s" },
          { p: "flow-main-2", c: "#e6edf7", d: "2.6s" },
          { p: "flow-fork-a", c: "#45d0c8", d: "3.4s" },
          { p: "flow-fork-b", c: "#ffb224", d: "3.4s" },
          { p: "flow-merge-a", c: "#45d0c8", d: "3.4s" },
          { p: "flow-merge-b", c: "#ffb224", d: "3.4s" },
          { p: "flow-out", c: "#ff7a6b", d: "2.6s" },
        ].map((dot, i) => (
          <circle key={i} r="3.2" fill={dot.c} opacity="0.9">
            <animateMotion dur={dot.d} repeatCount="indefinite" begin={i * 0.35 + "s"}>
              <mpath href={"#" + dot.p} />
            </animateMotion>
          </circle>
        ))}

        {NODES.map((n) => (
          <g key={n.label} onClick={() => onPick(n.file)} className="cursor-pointer group" role="button">
            <rect
              x={n.x} y={n.y} width={n.w} height="46"
              fill="rgba(20,29,46,0.92)" stroke={TONE_STROKE[n.tone]} strokeOpacity="0.55" strokeWidth="1.2"
              className="transition-all duration-200 group-hover:[stroke-opacity:1]"
            />
            <rect x={n.x} y={n.y} width="3" height="46" fill={TONE_STROKE[n.tone]} opacity="0.8" />
            <text x={n.x + 12} y={n.y + 19} fill="#e6edf7" fontSize="12" fontFamily="JetBrains Mono, monospace" fontWeight="700" letterSpacing="0.5">
              {n.label}
            </text>
            <text x={n.x + 12} y={n.y + 35} fill="#8ca0b8" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
              {n.sub}
            </text>
            <text x={n.x + n.w - 8} y={n.y - 5} textAnchor="end" fill={TONE_STROKE[n.tone]} fontSize="8.5" fontFamily="JetBrains Mono, monospace" opacity="0.75">
              {n.file}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}
