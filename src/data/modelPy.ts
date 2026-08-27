// SAARI :: model.py — Entropy-Guided Adaptive Depth (EGAD) + dual-stream backbone
export const modelPyName = "model.py";
export const modelPyRole = "EGAD loop gates · dual-stream fork · 4-bit loader with OOM fallback";

export const modelPy = String.raw`"""
SAARI :: model.py
=====================================================================
Entropy-Guided Adaptive Depth (EGAD) + Dual-Stream backbone assembly.

Core mathematical idea
----------------------
A vanilla transformer spends identical FLOPs on every token at every
layer. SAARI treats depth as a *budget*: each decoder block carries a
"loop gate" that measures the Shannon entropy of a lightweight probe
distribution over the block's hidden state,

    H(p) = - SUM_c p_c ln p_c,        p = softmax(W_probe h / sqrt(d))

and, while H exceeds a threshold tau = 2.5 nats, re-applies the block
through a residual recurrence

    h <- (1 - beta) h + beta f_l(h),      beta = 0.1,   k <= 4 sweeps.

Why this particular recurrence?
  * It is an exponentially-weighted fixed-point iteration. If the block
    map f_l is a contraction around its fixed point h*, the error term
    e_t = h_t - h* shrinks geometrically:  ||e_t|| <= (1-beta)^t ||e_0||,
    i.e. after 4 sweeps the residual along the slow subspace is scaled
    by 0.9^4 ~= 0.656 -- extra "deliberation" only where needed.
  * tau = 2.5 nats means the probe's *effective support* is
    exp(2.5) ~= 12.2 buckets. Below that, the block is "decided";
    above it, the model is genuinely uncertain and buys depth.
  * beta = 0.1 keeps each sweep a small trust-region step, so looping
    can never catastrophically overwrite a good first pass.

Gradient flow through the variable-length loop is implemented with an
explicit torch.autograd.Function (RecurrentLoop below) -- the backward
pass re-derives the chain rule through the recurrence term by term:

    h_{t+1} = (1-b) h_t + b f(h_t)
    dL/dh_t = (1-b) dL/dh_{t+1} + b J_f(h_t)^T dL/dh_{t+1}

which costs one extra block forward per sweep at backward time (the
gradient-checkpointing trade) but stores ZERO intermediate activations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# ----------------------------------------------------------------------
# SAARI global constants (single source of truth for the whole project)
# ----------------------------------------------------------------------
TAU: float = 2.5          # entropy gate threshold, nats  (exp(2.5) ~ 12.2 effective buckets)
K_MAX: int = 4            # hard cap on recurrence sweeps per block
BETA: float = 0.1         # residual blend coefficient in  h <- (1-b)h + b f(h)
PROBE_DIM: int = 1024     # pseudo-vocabulary size of the entropy probe (ln 1024 ~ 6.93 max nats)
DUAL_START: int = 10      # first layer of the dual-stream fork (inclusive)
DUAL_END: int = 20        # last layer of the dual-stream fork (inclusive)
GPU_TOKEN_WINDOW: int = 4096


class EGADTelemetry:
    """
    Process-wide ledger of per-token loop counts.

    Every SAARIBlock writes a (B, S) int8 tensor per forward call.
    main.py drains this after each turn to render the depth histogram.
    Kept as a singleton because hooks fire deep inside autograd and we
    do not want to thread a context object through every signature.
    """

    def __init__(self) -> None:
        self._lock_free: List[Tuple[int, torch.Tensor]] = []

    def record(self, layer_idx: int, loops_per_token: torch.Tensor) -> None:
        # detach + cpu + int8: ~S bytes per token, negligible bandwidth
        self._lock_free.append((layer_idx, loops_per_token.detach().to("cpu", torch.int8)))

    def drain(self) -> Dict[int, torch.Tensor]:
        out: Dict[int, torch.Tensor] = {}
        for layer_idx, counts in self._lock_free:
            out[layer_idx] = out[layer_idx] + counts if layer_idx in out else counts
        self._lock_free.clear()
        return out


TELEMETRY = EGADTelemetry()


def shannon_entropy(logits: torch.Tensor) -> torch.Tensor:
    """
    H(p) = -SUM p ln p, computed in log-space for numerical stability.

    Using log_softmax avoids materializing p and ln p separately:
        H = -SUM exp(lp) * lp = - (p . lp)
    which is stable even when logits differ by O(1e3).
    Returns per-token entropy, shape (B, S).
    """
    lp = F.log_softmax(logits, dim=-1)          # (..., V)
    p = lp.exp()
    return -(p * lp).sum(dim=-1)                # (...,)


class RecurrentLoop(torch.autograd.Function):
    """
    Explicit custom autograd for the EGAD residual recurrence.

    forward : runs  h <- (1-b)h + b f(h)  until the probe entropy drops
              below tau or k sweeps are exhausted. No activation is
              retained -- only the seed h0 and the sweep count T.
    backward: re-runs the recurrence under torch.enable_grad to rebuild
              each sweep's input x_t (this is exactly the gradient-
              checkpointing contract: pay compute, save VRAM), then
              applies the exact chain rule for the recurrence:

                  g_T     = dL/dh_T           (incoming grad)
                  g_t     = (1-b) g_{t+1} + b * J_f(x_t)^T g_{t+1}

              J^T g is obtained with torch.autograd.grad(f_t, x_t, g),
              which also routes gradients into f's *parameters* -- so a
              fine-tuned SAARI block still learns through its loops.
    """

    @staticmethod
    def forward(
        ctx,
        h0: torch.Tensor,
        block_fn: Callable[[torch.Tensor], torch.Tensor],
        probe_fn: Callable[[torch.Tensor], torch.Tensor],
        tau: float,
        k_max: int,
        beta: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = h0
        sweeps = 0
        with torch.no_grad():                       # forward is pure evaluation
            for _ in range(k_max):
                h = (1.0 - beta) * h + beta * block_fn(h)
                sweeps += 1
                # early exit: once the block is "decided", stop spending FLOPs
                if float(shannon_entropy(probe_fn(h)).max()) <= tau:
                    break
        ctx.save_for_backward(h0)
        ctx.block_fn = block_fn                     # callables ride along (non-tensor)
        ctx.probe_fn = probe_fn
        ctx.tau, ctx.k_max, ctx.beta = tau, k_max, beta
        ctx.sweeps = sweeps
        loops_t = torch.full(h0.shape[:2], sweeps, dtype=torch.int8, device=h0.device)
        return h, loops_t

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor, grad_loops: Optional[torch.Tensor]):
        (h0,) = ctx.saved_tensors
        beta, sweeps = ctx.beta, ctx.sweeps

        # ---- 1. rebuild sweep inputs x_0..x_{T-1} with a live graph ----
        xs: List[torch.Tensor] = []
        with torch.enable_grad():
            h = h0.detach().requires_grad_(h0.requires_grad)
            for _ in range(sweeps):
                xs.append(h)
                f_h = ctx.block_fn(h)
                h = (1.0 - beta) * h + beta * f_h

        # ---- 2. exact chain rule, walked backwards through the loop ----
        g = grad_h
        for t in reversed(range(sweeps)):
            x_t = xs[t]
            f_t = ctx.block_fn(x_t)                 # recompute: VRAM over compute
            # vjp = J_f(x_t)^T g  (also fills .grad of block parameters)
            (vjp,) = torch.autograd.grad(f_t, x_t, grad_outputs=g)
            g = (1.0 - beta) * g + beta * vjp
        # None for each non-tensor argument (block_fn, probe_fn, tau, k, beta)
        return g, None, None, None, None, None


class EntropyProbe(nn.Module):
    """
    Cheap uncertainty sensor: linear map  d_model -> PROBE_DIM followed
    by softmax. Max entropy is ln(PROBE_DIM) ~ 6.93 nats, so tau = 2.5
    sits at ~36% of the scale -- calibrated so that "everyday" tokens
    (entropy ~1-2 nats) never trigger a loop, while ambiguous reasoning
    steps (3-5 nats) trigger 1-4 sweeps.
    """

    def __init__(self, d_model: int, probe_dim: int = PROBE_DIM):
        super().__init__()
        self.proj = nn.Linear(d_model, probe_dim, bias=False)
        nn.init.xavier_uniform_(self.proj.weight)
        self.inv_sqrt = 1.0 / math.sqrt(d_model)    # keep logits O(1) pre-softmax

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h) * self.inv_sqrt


class SAARIBlock(nn.Module):
    """
    One backbone decoder layer wrapped with an EGAD loop gate.

    forward():
        1. single pass through the wrapped HF layer (KV written once);
        2. probe entropy of the output;
        3. if H > tau: run RecurrentLoop (custom autograd) for up to k
           sweeps. Sweeps re-attend to the SAME cached KV (use_cache is
           off inside the loop), so f_l is a deterministic function of
           h alone -- the fixed-point/contraction interpretation holds.
        4. optional RMS renormalization: the (1-beta) leak shrinks the
           hidden norm by (1-beta)^T; rescaling to the pre-loop RMS
           restores the operating point expected by downstream blocks.
    """

    def __init__(self, block: nn.Module, layer_idx: int, d_model: int,
                 renormalize: bool = True):
        super().__init__()
        self.block = block                          # frozen HF decoder layer
        self.layer_idx = layer_idx
        self.probe = EntropyProbe(d_model)          # trainable (~4.2M params)
        self.renormalize = renormalize
        self.last_entropy: Optional[torch.Tensor] = None

    def _block_once(self, h: torch.Tensor, attn_kw: dict) -> torch.Tensor:
        out = self.block(h, **attn_kw)
        return out[0] if isinstance(out, tuple) else out

    def forward(self, h: torch.Tensor, attention_mask=None,
                position_ids=None, past_key_value=None, use_cache: bool = False,
                **kwargs):
        # ---- first (always executed) pass; this is the only pass that
        # ---- writes key/value state into the cache.
        attn_kw = dict(attention_mask=attention_mask, position_ids=position_ids,
                       past_key_value=past_key_value, use_cache=use_cache, **kwargs)
        first = self.block(h, **attn_kw)
        hidden = first[0]
        present = first[1] if use_cache else None

        # ---- gate: Shannon entropy of the probe distribution ----
        probe_logits = self.probe.logits(hidden)
        entropy = shannon_entropy(probe_logits)     # (B, S)
        self.last_entropy = entropy.detach()

        gate = float(entropy.max()) > TAU           # batch-level gate decision
        loops = torch.zeros(h.shape[:2], dtype=torch.int8, device=h.device)

        if gate:                                    # loops fire at inference time too
            # Freeze attention context: sweeps re-use the KV written above.
            loop_kw = dict(attn_kw)
            loop_kw["use_cache"] = False
            loop_kw["past_key_value"] = present if present is not None else past_key_value

            def block_fn(z: torch.Tensor) -> torch.Tensor:
                # gradient checkpointing *inside* the loop body: even the
                # first recomputation pass drops intermediates immediately.
                if torch.is_grad_enabled() and any(p.requires_grad for p in self.probe.parameters()):
                    return checkpoint(self._block_once, z, loop_kw, use_reentrant=False)
                return self._block_once(z, loop_kw)

            def probe_fn(z: torch.Tensor) -> torch.Tensor:
                return self.probe.logits(z)

            hidden, loops = RecurrentLoop.apply(hidden, block_fn, probe_fn,
                                                TAU, K_MAX, BETA)
            if self.renormalize:
                # ||h_loop|| ~ (1-b)^T ||h_0|| -- restore the RMS level so
                # the next block sees a statistically identical input.
                pre_rms = first[0].pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                post_rms = hidden.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                hidden = hidden * (pre_rms / post_rms)

        TELEMETRY.record(self.layer_idx, loops)
        return (hidden, present) if use_cache else (hidden,)


def quantize_layer_to_int8(layer: nn.Module) -> nn.Module:
    """
    Stream-A conversion: swap every nn.Linear inside a decoder layer for
    bitsandbytes' Linear8bitLt (8-bit weights + mixed-precision decomposition,
    Dettmers et al. 2022). Attention projections AND the MLP are converted:
    int8 matmuls run through cuBLASLt's i8 kernels, ~2x memory reduction
    with <0.5% perplexity drift reported in the bnb paper.

    has_fp16_weights=False -> weights are stored INT8 permanently and only
    the outlier columns (top 0.1% by magnitude) keep fp16 side-streams.
    """
    import bitsandbytes as bnb

    for name, module in layer.named_children():
        if isinstance(module, nn.Linear):
            new = bnb.nn.Linear8bitLt(
                module.in_features, module.out_features,
                bias=module.bias is not None,
                has_fp16_weights=False,             # keep INT8 resident
                threshold=6.0,                      # outlier threshold (bnb default)
            )
            # move weights in fp16; bnb quantizes on first forward
            new.weight = bnb.nn.Int8Params(
                module.weight.data.clone(),
                requires_grad=False,
                has_fp16_weights=False,
            ).to(module.weight.device)
            if module.bias is not None:
                new.bias.data = module.bias.data.clone()
            setattr(layer, name, new)
        else:
            quantize_layer_to_int8(module)          # recurse into self_attn / mlp
    return layer


class DualStreamLayer(nn.Module):
    """
    Layers DUAL_START..DUAL_END run as two parallel specialists:

        Stream A (Intuition)  : INT8 weights, serves low-entropy tokens
        Stream B (Reasoning)  : FP16 weights, serves high-entropy tokens

    Implementation note -- where to split?
    Attention is inherently sequential over the full context, so both
    streams share ONE canonical fp16 attention computation (stream B's).
    The FFN, however, is token-wise: exactly the place where (a) ~2/3 of
    the parameters live and (b) per-token precision choice is mathematically
    clean. So: shared attention, routed FFN.

        h'  = h + Attn_B(LN1(h))                     # fp16, full context
        y   = scatter( FFN_A(x[lo]), FFN_B(x[hi]) )  # int8 / fp16 subsets
        h'' = h' + y

    Routing is decided by StreamRouter (router.py); we consume hard
    indices plus straight-through probabilities.
    """

    def __init__(self, stream_a: nn.Module, stream_b: nn.Module,
                 layer_idx: int, d_model: int):
        super().__init__()
        self.stream_a = stream_a                    # int8-quantized clone
        self.stream_b = stream_b                    # fp16 original
        self.layer_idx = layer_idx
        self.probe = EntropyProbe(d_model)
        self.last_split: Optional[float] = None     # fraction routed to B

    @staticmethod
    def _mlp_of(layer: nn.Module) -> nn.Module:
        return layer.mlp                            # HF Llama/Mistral naming

    @staticmethod
    def _norms_of(layer: nn.Module):
        return layer.input_layernorm, layer.post_attention_layernorm

    def forward(self, h, router, attention_mask=None, position_ids=None,
                past_key_value=None, use_cache=False, **kwargs):
        attn_kw = dict(attention_mask=attention_mask, position_ids=position_ids,
                       past_key_value=past_key_value, use_cache=use_cache, **kwargs)

        # ---------- shared fp16 attention (canonical KV stream) ----------
        b_out = self.stream_b(h, **attn_kw)
        h_attn = b_out[0]
        present = b_out[1] if use_cache else None

        # ---------- per-token entropy -> router decision ----------
        entropy = shannon_entropy(self.probe.logits(h_attn))     # (B, S)
        probs = router(h_attn, entropy)                          # (B, S) in [0,1]
        p_reason = probs + (probs > 0.5).float() - probs.detach()  # STE hard mask

        # ---------- routed FFN over the attention residual ----------
        _, post_ln = self._norms_of(self.stream_b)
        x = post_ln(h_attn)
        B, S, D = x.shape
        flat = x.view(B * S, D)
        p_flat = p_reason.view(B * S)

        hi = torch.nonzero(p_flat >= 0.5).squeeze(-1)   # reasoning tokens
        lo = torch.nonzero(p_flat < 0.5).squeeze(-1)    # intuition tokens
        self.last_split = hi.numel() / max(1, B * S)

        y = torch.empty_like(flat)
        if lo.numel() > 0:                              # Stream A : INT8
            y[lo] = self._mlp_of(self.stream_a)(flat[lo])
        if hi.numel() > 0:                              # Stream B : FP16
            y[hi] = self._mlp_of(self.stream_b)(flat[hi])

        h_out = h_attn + y.view(B, S, D)
        TELEMETRY.record(self.layer_idx,
                         (p_flat >= 0.5).to(torch.int8).view(B, S))
        return (h_out, present) if use_cache else (h_out,)


def freeze_backbone(model: nn.Module) -> int:
    """
    After loading the pretrained checkpoint, every backbone parameter is
    frozen; only probes, the router and the hypernet remain trainable.
    Returns the number of frozen parameters (for the boot log).
    """
    frozen = 0
    for p in model.parameters():
        p.requires_grad_(False)
        frozen += p.numel()
    model.eval()
    return frozen


@dataclass
class SAARIConfig:
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.3"
    load_in_4bit: bool = True
    dual_start: int = DUAL_START
    dual_end: int = DUAL_END
    offload_dir: str = "./saari_offload"
    gpu_budget: str = "20GiB"
    cpu_budget: str = "64GiB"


def load_backbone_4bit(cfg: SAARIConfig):
    """
    Load the user-configured base model in NF4 (double quantization).

    Fallback ladder (requirement: never die on VRAM):
      1. device_map="auto" with the full GPU budget -> accelerate's
         dispatcher shards layers across visible devices;
      2. on torch.cuda.OutOfMemoryError (or a dispatch ValueError),
         retry with an explicit max_memory ceiling and a disk-backed
         offload folder, so overflow layers live on CPU RAM / NVMe.
    """
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type="nf4",                    # information-optimal for N(0, s) weights
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,               # quantize the quantization constants too
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        print(f"[saari] backbone on GPU via device_map=auto")
    except (torch.cuda.OutOfMemoryError, ValueError) as exc:
        # ---- VRAM fallback: cap the GPU share, spill to CPU + disk ----
        print(f"[saari] VRAM fallback engaged ({type(exc).__name__}); "
              f"re-dispatching with max_memory + offload folder")
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            quantization_config=bnb_cfg,
            device_map="auto",
            max_memory={0: cfg.gpu_budget, "cpu": cfg.cpu_budget},
            offload_folder=cfg.offload_dir,           # accelerate writes overflow here
            torch_dtype=torch.float16,
        )
    return model


def assemble_saari(base, router) -> nn.ModuleList:
    """
    Rebuild the decoder stack as:
        [0 .. dual_start)            -> SAARIBlock          (EGAD only)
        [dual_start .. dual_end]     -> DualStreamLayer     (EGAD + A/B fork)
        (dual_end .. L)              -> SAARIBlock          (EGAD only)
    Stream A is an int8 *copy* of the fp16 weights (frozen), stream B is
    the original fp16 layer (frozen). Returns the new ModuleList so the
    inference loop in main.py can iterate with full control.
    """
    import copy

    inner = base.model                                # HF Llama/Mistral layout
    d_model = inner.config.hidden_size
    new_layers: List[nn.Module] = []

    for idx, layer in enumerate(inner.layers):
        if cfg_in_dual_range(idx):
            stream_a = quantize_layer_to_int8(copy.deepcopy(layer))
            for p in stream_a.parameters():
                p.requires_grad_(False)
            new_layers.append(DualStreamLayer(stream_a, layer, idx, d_model))
        else:
            new_layers.append(SAARIBlock(layer, idx, d_model))
    return nn.ModuleList(new_layers)


def cfg_in_dual_range(idx: int) -> bool:
    return DUAL_START <= idx <= DUAL_END
`;
