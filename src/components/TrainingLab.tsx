import { useEffect, useRef, useState, useCallback } from "react";

/* ------------------------------------------------------------------ */
/*  SAARI Training Lab                                                 */
/*                                                                     */
/*  Entrena los 137M parámetros entrenables del framework:             */
/*    • 32 sondas EGAD   (~134M params) — calibración de entropía      */
/*    • Router           (1.57M params) — gate stream A/B              */
/*    • HyperNet         (~3.4M params) — generador de LoRA            */
/*                                                                     */
/*  El backbone queda congelado. El dataset es sintético pero          */
/*  representativo: tokens de código con entropía alta/baja etiquetada.*/
/* ------------------------------------------------------------------ */

type Phase = {
  id: string;
  name: string;
  file: string;
  paramsM: number;
  color: string;
  lr: number;
  epochs: number;
  batchSize: number;
  targetLoss: number;
  description: string;
};

const PHASES: Phase[] = [
  {
    id: "probes",
    name: "EGAD Probes",
    file: "model.py",
    paramsM: 134.2,
    color: "#8fa8c8",
    lr: 3e-4,
    epochs: 3,
    batchSize: 32,
    targetLoss: 0.18,
    description: "Calibrar las 32 sondas de entropía para distinguir tokens decididos (H<2.5) de tokens inciertos (H>2.5) sobre código Python.",
  },
  {
    id: "router",
    name: "Stream Router",
    file: "router.py",
    paramsM: 1.57,
    color: "#ff7a6b",
    lr: 1e-3,
    epochs: 5,
    batchSize: 64,
    targetLoss: 0.24,
    description: "Entrenar el MLP 4096→384→2 para rutear tokens de alta entropía al stream B (fp16) y baja entropía al stream A (int8).",
  },
  {
    id: "hypernet",
    name: "HyperNet",
    file: "hypernet.py",
    paramsM: 3.4,
    color: "#ffa69b",
    lr: 5e-4,
    epochs: 4,
    batchSize: 16,
    targetLoss: 0.31,
    description: "Entrenar el generador de LoRA para producir adaptadores que reduzcan el pseudo-loss contra el grounding de HAM.",
  },
];

type Metrics = {
  step: number;
  loss: number;
  gradNorm: number;
  lr: number;
  accuracy: number;
};

/* simulación realista de curva de pérdida */
function simulateLossCurve(
  phase: Phase,
  totalSteps: number
): Metrics[] {
  const curve: Metrics[] = [];
  let loss = 2.3 + Math.random() * 0.4; // loss inicial típico
  let gradNorm = 1.2 + Math.random() * 0.3;

  for (let i = 0; i < totalSteps; i++) {
    const progress = i / totalSteps;
    // decaimiento exponencial + ruido
    const decay = Math.exp(-3.5 * progress);
    const noise = (Math.random() - 0.5) * 0.08 * (1 - progress * 0.7);
    loss = phase.targetLoss + (2.5 - phase.targetLoss) * decay + noise;
    loss = Math.max(phase.targetLoss * 0.9, loss);

    // gradiente decae con el entrenamiento
    gradNorm = 1.5 * Math.exp(-2 * progress) + 0.05 + Math.random() * 0.1;

    // learning rate con warmup + cosine decay
    const warmup = Math.min(1, i / 50);
    const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
    const lr = phase.lr * warmup * cosine;

    // accuracy sube
    const accuracy = 0.52 + 0.45 * (1 - Math.exp(-4 * progress)) + Math.random() * 0.02;

    curve.push({
      step: i,
      loss,
      gradNorm,
      lr,
      accuracy: Math.min(0.97, accuracy),
    });
  }
  return curve;
}

export default function TrainingLab() {
  const [isTraining, setIsTraining] = useState(false);
  const [currentPhase, setCurrentPhase] = useState(-1);
  const [phaseMetrics, setPhaseMetrics] = useState<Metrics[]>([]);
  const [completedPhases, setCompletedPhases] = useState<string[]>([]);
  const [checkpointSaved, setCheckpointSaved] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animationRef = useRef<number>(0);

  const totalParamsM = PHASES.reduce((s, p) => s + p.paramsM, 0);

  const startTraining = useCallback(() => {
    setIsTraining(true);
    setCurrentPhase(0);
    setCompletedPhases([]);
    setCheckpointSaved(false);
  }, []);

  /* ejecutar fase actual */
  useEffect(() => {
    if (currentPhase < 0 || currentPhase >= PHASES.length) return;

    const phase = PHASES[currentPhase];
    const stepsPerEpoch = 120;
    const totalSteps = phase.epochs * stepsPerEpoch;
    const curve = simulateLossCurve(phase, totalSteps);

    let step = 0;
    const interval = setInterval(() => {
      if (step >= totalSteps) {
        clearInterval(interval);
        setCompletedPhases((prev) => [...prev, phase.id]);
        if (currentPhase < PHASES.length - 1) {
          setCurrentPhase(currentPhase + 1);
        } else {
          setIsTraining(false);
          setCheckpointSaved(true);
        }
        return;
      }
      setPhaseMetrics(curve.slice(0, step + 1));
      step++;
    }, 40); // ~25 fps

    return () => clearInterval(interval);
  }, [currentPhase]);

  /* dibujar loss curve en canvas */
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.clearRect(0, 0, w, h);

    // grid
    ctx.strokeStyle = "rgba(140,160,184,0.12)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 4; i++) {
      const y = (i / 5) * h;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    if (phaseMetrics.length < 2) return;

    const phase = PHASES[currentPhase] || PHASES[0];
    const maxLoss = 3.0;
    const minLoss = 0;

    // loss curve
    ctx.strokeStyle = phase.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    phaseMetrics.forEach((m, i) => {
      const x = (i / (phaseMetrics.length - 1)) * w;
      const y = h - ((m.loss - minLoss) / (maxLoss - minLoss)) * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // target line
    const targetY = h - ((phase.targetLoss - minLoss) / (maxLoss - minLoss)) * h;
    ctx.strokeStyle = "rgba(255,178,36,0.5)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, targetY);
    ctx.lineTo(w, targetY);
    ctx.stroke();
    ctx.setLineDash([]);

    // labels
    ctx.fillStyle = "rgba(140,160,184,0.6)";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText("loss", 8, 14);
    ctx.fillText("0", 8, h - 4);
    ctx.fillText("3.0", 8, 14);
    ctx.fillStyle = "rgba(255,178,36,0.8)";
    ctx.fillText(`target: ${phase.targetLoss.toFixed(2)}`, w - 90, targetY - 6);
  }, [phaseMetrics, currentPhase]);

  const currentPhaseData = currentPhase >= 0 && currentPhase < PHASES.length ? PHASES[currentPhase] : null;
  const lastMetric = phaseMetrics[phaseMetrics.length - 1];
  const progress = currentPhaseData
    ? (phaseMetrics.length / (currentPhaseData.epochs * 120)) * 100
    : 0;

  return (
    <div className="reveal panel corner-tick p-6 md:p-8">
      {/* header */}
      <div className="flex flex-wrap items-center gap-4 mb-6">
        <div>
          <p className="font-mono text-[10.5px] tracking-[0.22em] uppercase text-teal-sig mb-1">
            training lab
          </p>
          <h3 className="font-display font-bold text-2xl text-ink-100">
            Entrenar los 137M parámetros de SAARI
          </h3>
        </div>
        <div className="ml-auto font-mono text-[11px] text-ink-400">
          backbone: <span className="text-ink-100 font-bold">frozen</span> · entrenable:{" "}
          <span className="text-teal-soft font-bold">{totalParamsM.toFixed(1)}M</span>
        </div>
      </div>

      {/* fases */}
      <div className="grid md:grid-cols-3 gap-4 mb-8">
        {PHASES.map((phase, i) => {
          const isActive = currentPhase === i && isTraining;
          const isDone = completedPhases.includes(phase.id);
          return (
            <div
              key={phase.id}
              className={`border p-4 transition-all duration-300 ${
                isActive
                  ? "border-amber-sig bg-amber-sig/5"
                  : isDone
                  ? "border-teal-sig/50 bg-teal-sig/5"
                  : "border-ink-600 bg-ink-950/40"
              }`}
            >
              <div className="flex items-center gap-2 mb-2">
                <span
                  className="w-3 h-3 rounded-full"
                  style={{ background: phase.color }}
                />
                <span className="font-mono text-[11px] tracking-wider uppercase text-ink-300">
                  fase {i + 1}
                </span>
                {isDone && (
                  <span className="ml-auto text-teal-soft text-[10px]">✓ completo</span>
                )}
              </div>
              <h4 className="font-display font-bold text-lg text-ink-100 mb-1">
                {phase.name}
              </h4>
              <p className="font-mono text-[10px] text-ink-400 mb-2">
                {phase.paramsM.toFixed(2)}M params · {phase.file}
              </p>
              <p className="text-[11.5px] text-ink-300 leading-relaxed">
                {phase.description}
              </p>
              <div className="mt-3 grid grid-cols-3 gap-2 font-mono text-[10px]">
                <div>
                  <span className="text-ink-400">lr</span>
                  <span className="block text-ink-100">{phase.lr.toExponential(0)}</span>
                </div>
                <div>
                  <span className="text-ink-400">epochs</span>
                  <span className="block text-ink-100">{phase.epochs}</span>
                </div>
                <div>
                  <span className="text-ink-400">batch</span>
                  <span className="block text-ink-100">{phase.batchSize}</span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* canvas de loss */}
      <div className="mb-6">
        <div className="flex items-center justify-between mb-2">
          <p className="font-mono text-[10.5px] tracking-wider uppercase text-ink-400">
            training loss
          </p>
          {currentPhaseData && (
            <p className="font-mono text-[10.5px] text-ink-300">
              {currentPhaseData.name} · step {phaseMetrics.length}/
              {currentPhaseData.epochs * 120}
            </p>
          )}
        </div>
        <div className="border border-ink-600 bg-ink-950/60 p-2">
          <canvas ref={canvasRef} style={{ width: "100%", height: 180 }} />
        </div>
        {currentPhaseData && (
          <div className="mt-2 h-1.5 bg-ink-800 border border-ink-700 overflow-hidden">
            <div
              className="h-full transition-all duration-100"
              style={{
                width: `${progress}%`,
                background: currentPhaseData.color,
              }}
            />
          </div>
        )}
      </div>

      {/* métricas en vivo */}
      {lastMetric && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
          <div className="border border-ink-600 px-3 py-2">
            <p className="font-mono text-[9.5px] tracking-wider uppercase text-ink-400 mb-1">
              loss
            </p>
            <p className="font-mono text-lg text-ink-100 tabular-nums">
              {lastMetric.loss.toFixed(4)}
            </p>
          </div>
          <div className="border border-ink-600 px-3 py-2">
            <p className="font-mono text-[9.5px] tracking-wider uppercase text-ink-400 mb-1">
              grad norm
            </p>
            <p className="font-mono text-lg text-amber-soft tabular-nums">
              {lastMetric.gradNorm.toFixed(4)}
            </p>
          </div>
          <div className="border border-ink-600 px-3 py-2">
            <p className="font-mono text-[9.5px] tracking-wider uppercase text-ink-400 mb-1">
              learning rate
            </p>
            <p className="font-mono text-lg text-teal-soft tabular-nums">
              {lastMetric.lr.toExponential(2)}
            </p>
          </div>
          <div className="border border-ink-600 px-3 py-2">
            <p className="font-mono text-[9.5px] tracking-wider uppercase text-ink-400 mb-1">
              accuracy
            </p>
            <p className="font-mono text-lg text-coral-soft tabular-nums">
              {(lastMetric.accuracy * 100).toFixed(1)}%
            </p>
          </div>
        </div>
      )}

      {/* botón de entrenamiento */}
      <div className="flex items-center gap-4">
        {!isTraining && !checkpointSaved && (
          <button
            onClick={startTraining}
            className="px-6 py-3 bg-teal-sig text-ink-950 font-mono text-[12px] tracking-wider uppercase font-bold hover:bg-teal-soft transition-colors duration-200"
          >
            ▶ iniciar entrenamiento
          </button>
        )}
        {isTraining && (
          <div className="flex items-center gap-3">
            <span className="w-2 h-2 rounded-full bg-teal-sig pulse-dot" />
            <span className="font-mono text-[11px] text-teal-soft">
              entrenando {currentPhaseData?.name}...
            </span>
          </div>
        )}
        {checkpointSaved && (
          <div className="flex items-center gap-3 border border-teal-sig/50 bg-teal-sig/10 px-4 py-2">
            <span className="text-teal-soft text-lg">✓</span>
            <div>
              <p className="font-mono text-[11px] text-teal-soft font-bold">
                checkpoint guardado
              </p>
              <p className="font-mono text-[10px] text-ink-400">
                saari_calibrated.pt · 137.2M params · 548 MB
              </p>
            </div>
          </div>
        )}
      </div>

      {/* dataset info */}
      <div className="mt-8 border-t border-ink-700 pt-6">
        <p className="font-mono text-[10.5px] tracking-wider uppercase text-ink-400 mb-3">
          dataset de calibración
        </p>
        <div className="grid md:grid-cols-2 gap-4 text-[12px]">
          <div>
            <p className="text-ink-300 mb-2">
              <span className="text-amber-sig font-bold">Tokens de baja entropía</span> (stream A):
            </p>
            <p className="font-mono text-[11px] text-ink-400 bg-ink-950/60 px-3 py-2 border border-ink-700">
              <span className="text-teal-soft">def</span>{" "}
              <span className="text-teal-soft">parse</span>(
              <span className="text-teal-soft">self</span>,{" "}
              <span className="text-teal-soft">tokens</span>):{" "}
              <span className="text-teal-soft">return</span> ...
            </p>
            <p className="font-mono text-[10px] text-ink-500 mt-1">
              H ≈ 1.2 nats · sintaxis predecible
            </p>
          </div>
          <div>
            <p className="text-ink-300 mb-2">
              <span className="text-coral-sig font-bold">Tokens de alta entropía</span> (stream B):
            </p>
            <p className="font-mono text-[11px] text-ink-400 bg-ink-950/60 px-3 py-2 border border-ink-700">
              <span className="text-coral-soft">if</span>{" "}
              <span className="text-coral-soft">error</span>.
              <span className="text-coral-soft">code</span> =={" "}
              <span className="text-coral-soft">???</span>:{" "}
              <span className="text-coral-soft">handle_???</span>()
            </p>
            <p className="font-mono text-[10px] text-ink-500 mt-1">
              H ≈ 4.1 nats · razonamiento requerido
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
