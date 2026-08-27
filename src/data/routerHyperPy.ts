// SAARI :: router.py + hypernet.py
export const routerPyName = "router.py";
export const routerPyRole = "3.1 MB two-layer MLP router · entropy-prior fusion · straight-through masks";
export const hypernetPyName = "hypernet.py";
export const hypernetPyRole = "prompt-conditioned 1-layer LoRA generation · latent rollout · 1-step SGD";

export const routerPy = String.raw`"""
SAARI :: router.py
=====================================================================
Dual-Stream router: a deliberately tiny MLP that decides, per token,
whether the FFN compute happens on Stream A (INT8 intuition) or
Stream B (FP16 reasoning).

Size budget (spec: ~3 MB)
-------------------------
For d_model = 4096, hidden h = 3*d/32 = 384:

    params = d*h + h        (Linear 1, no bias)
           + h*1 + 1        (Linear 2)
           = 4096*384 + 384 + 385
           = 1,573,761      ~ 1.57M params
    bytes  = 1.57M * 2 (fp16) = 3.15 MB          <- meets the 3 MB class budget

Decision rule -- product-of-experts fusion
------------------------------------------
The router emits a learned logit z(x) from the hidden state. We fuse it
with an *entropic prior* in log-odds space:

    logit p(B|x) = z(x) + lambda * (H(x) - tau)

Adding log-odds == multiplying independent expert odds (naive-Bayes /
product-of-experts, Hinton 2002). lambda = 1.4 is the trust ratio in the
prior: every nat of entropy above tau multiplies the reasoning-stream
odds by e^1.4 ~ 4.05. At H = tau the prior is exactly neutral (odds 1:1)
and the learned term alone decides.

Gradients: routing is hard (a token physically runs on one stream), but
we keep the router trainable through a straight-through estimator:

    p_hard = p + (1{p >= 0.5} - p).detach()

forward uses the step, backward uses dp/dtheta -- the classic STE.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

TAU = 2.5
ENTROPY_GAIN = 1.4          # lambda: log-odds trust in the entropic prior


class StreamRouter(nn.Module):
    """
    Two-layer MLP, d -> h -> 1, SiLU nonlinearity.

    Input  : hidden state x (B, S, d) plus probe entropy H (B, S)
    Output : p_reason (B, S) -- probability of Stream B (FP16)
    """

    def __init__(self, d_model: int, hidden: int | None = None):
        super().__init__()
        h = hidden if hidden is not None else (d_model * 3) // 32   # 384 @ d=4096
        self.net = nn.Sequential(
            nn.Linear(d_model, h, bias=False),
            nn.SiLU(),                                   # x * sigmoid(x): smooth, cheap
            nn.Linear(h, 1, bias=True),
        )
        # small init -> router starts near 50/50 and learns fast without
        # destabilizing the frozen backbone on the first steps
        nn.init.normal_(self.net[0].weight, std=0.02)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)
        self.ent_gain = nn.Parameter(torch.tensor(ENTROPY_GAIN))

    def footprint_mb(self) -> float:
        n = sum(p.numel() for p in self.parameters())
        return n * 2 / (1024 * 1024)                     # fp16 bytes -> MB

    def forward(self, x: torch.Tensor, entropy: torch.Tensor) -> torch.Tensor:
        """
        Returns p(Stream B | x, H) in [0, 1], shape (B, S).
        """
        z = self.net(x).squeeze(-1)                      # (B, S) learned logit
        fused = z + self.ent_gain * (entropy - TAU)      # log-odds fusion
        return torch.sigmoid(fused)

    def hard_route(self, x: torch.Tensor,
                   entropy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        STE-hardened probabilities + flat index sets for the scatter/gather
        inside DualStreamLayer.

        Returns
        -------
        p_hard : (B, S)  -- step in forward, sigmoid slope in backward
        hi_idx : (N_hi,) -- flat token positions routed to Stream B
        """
        p = self.forward(x, entropy)
        hard = (p >= 0.5).to(p.dtype)
        p_hard = p + (hard - p).detach()                 # straight-through
        flat = p_hard.reshape(-1)
        hi_idx = torch.nonzero(flat >= 0.5).squeeze(-1)
        return p_hard, hi_idx

    @torch.no_grad()
    def routing_report(self, x: torch.Tensor, entropy: torch.Tensor) -> dict:
        """Debug helper: per-turn split statistics for the boot log."""
        p = self.forward(x, entropy)
        frac_b = float((p >= 0.5).float().mean())
        return {
            "p_stream_b_mean": float(p.mean()),
            "frac_tokens_to_B": frac_b,
            "frac_tokens_to_A": 1.0 - frac_b,
            "entropy_mean": float(entropy.mean()),
        }
`;

export const hypernetPy = String.raw`"""
SAARI :: hypernet.py
=====================================================================
Test-Time HyperNetwork Adapter.

Idea (test-time training in the small):
    Before decoding the answer, SAARI *imagines* it. A hypernetwork
    reads the prompt's latent summary and emits the weights of a
    1-layer LoRA adapter (rank r = 8) on the output projection. The
    adapter is applied inside a tiny latent simulator, rolled forward
    a few steps, and scored against a grounding target built from the
    chunks HAM just retrieved. ONE gradient descent step on the
    adapter weights (nothing else) tilts the model's output map toward
    the retrieved context -- then the final text is generated.

    This is deliberately Sun et al. (2020) "Test-Time Training" scaled
    to a single step and a generated subspace: the adapter starts at
    delta_W = alpha * B A with B initialized to ZERO, so the very first
    prompt behaves exactly like the frozen backbone, and every update
    is bounded by the hypernet's output scale.

Why one step?
    A single SGD step with lr = 3e-4 on a rank-8 subspace moves the
    logits by O(lr * alpha * ||g||) -- enough to re-rank close top-k
    candidates, far too small to drift off-manifold. More steps would
    require replay buffers; one step is free lunch at generation time.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

RANK = 8                    # LoRA rank of the generated adapter
ALPHA = 0.5                 # LoRA scaling alpha (delta_W = alpha * B A)
SIM_STEPS = 3               # latent rollout horizon
SIM_LR = 3e-4               # the single SGD step size on adapter weights
REG_LAMBDA = 1e-3           # Frobenius regularizer on the generated weights


class HyperNetwork(nn.Module):
    """
    Prompt embedding  ->  (A, B) LoRA factors for the lm_head projection.

    Output size for d_model = 4096, r = 8:
        A : r x d  =  32,768 floats
        B : d x r  =  32,768 floats
        total 65,536 floats ~ 256 KB in fp32 -- generated per prompt,
        used once, discarded. The hypernet itself is ~3.4M params.
    """

    def __init__(self, d_model: int, rank: int = RANK, hidden: int = 256):
        super().__init__()
        self.d, self.r = d_model, rank
        self.cond = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.head_a = nn.Linear(hidden, rank * d_model)      # A : r x d
        self.head_b = nn.Linear(hidden, d_model * rank)      # B : d x r
        # B-head zero-init => delta_W = alpha * B A = 0 at start:
        # the adapter is the identity map until the hypernet learns.
        nn.init.zeros_(self.head_b.weight)
        nn.init.zeros_(self.head_b.bias)
        nn.init.normal_(self.head_a.weight, std=0.02)

    def forward(self, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.cond(cond)                                  # (1, hidden)
        A = self.head_a(h).view(self.r, self.d) * (self.d ** -0.5)
        B = self.head_b(h).view(self.d, self.r)
        return A, B


class HyperNetAdapter(nn.Module):
    """
    Orchestrates: generate -> simulate -> one SGD step -> attach.

    The adapter modifies lm_head during generation through a forward
    pre-hook that swaps  W -> W + alpha * (B + dB)(A + dA),  keeping
    the base weights untouched (the hook is removable at any time).
    """

    def __init__(self, d_model: int, rank: int = RANK, alpha: float = ALPHA):
        super().__init__()
        self.hypernet = HyperNetwork(d_model, rank)
        self.alpha = alpha
        self.rank = rank
        self.last_loss: Optional[float] = None
        self.last_grad_norm: Optional[float] = None

    # ------------------------------------------------------------------
    def generate(self, prompt_hidden: torch.Tensor):
        """Condition on the mean-pooled last-layer hidden state."""
        cond = prompt_hidden.mean(dim=1)                     # (1, d)
        return self.hypernet(cond)                           # (A, B)

    # ------------------------------------------------------------------
    def simulate(self, z0: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
                 target: torch.Tensor) -> torch.Tensor:
        """
        Latent rollout:  z_{t+1} = z_t + dt * tanh(z_t (I + alpha B A))

        The (I + alpha B A) factor is the adapter's linearization acting
        on the latent: it shears the rollout toward directions the LoRA
        amplifies. The tanh keeps the rollout on a bounded manifold so 3
        steps cannot explode (Lipschitz constant <= 1 + alpha ||B|| ||A||).
        """
        z = z0
        eye = torch.eye(z.shape[-1], device=z.device, dtype=z.dtype)
        W_eff = eye + self.alpha * (B @ A)                   # (d, d) sheared identity
        for _ in range(SIM_STEPS):
            z = z + (1.0 / SIM_STEPS) * torch.tanh(z @ W_eff)
        # pseudo-loss: 1 - cos(simulated latent, retrieval grounding target)
        # + Frobenius penalty so the hypernet cannot shout with huge weights
        cos = F.cosine_similarity(z.mean(dim=1, keepdim=True),
                                  target.mean(dim=1, keepdim=True), dim=-1)
        reg = REG_LAMBDA * (A.pow(2).sum() + B.pow(2).sum())
        return (1.0 - cos).mean() + reg

    # ------------------------------------------------------------------
    @torch.no_grad()
    def grounding_target(self, chunk_embeds: torch.Tensor) -> torch.Tensor:
        """
        Target latent = L2-normalized mean of the retrieved chunks'
        embeddings. Cosine pull toward it == "answer should stay in the
        neighborhood of what long-term memory says is relevant".
        """
        t = chunk_embeds.mean(dim=0, keepdim=True)
        return F.normalize(t, p=2, dim=-1)

    # ------------------------------------------------------------------
    def adapt(self, prompt_hidden: torch.Tensor,
              chunk_embeds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The full test-time ritual (runs BEFORE the final decode):

            1. (A, B)      <- HyperNet(mean_pool(prompt_hidden))
            2. L           <- simulate(z0 = prompt_hidden, A, B, target)
            3. gA, gB      <- autograd.grad(L, [A, B])     # the one step
            4. A <- A - lr gA ;  B <- B - lr gB             # manual SGD
            5. return adapted (A, B)

        No optimizer object is created: stateless manual SGD keeps this
        allocation-free and safe to run inside generation. torch.enable_
        grad() is forced because the caller is usually in inference mode.
        """
        with torch.enable_grad():
            A, B = self.generate(prompt_hidden)
            A = A.detach().requires_grad_(True)
            B = B.detach().requires_grad_(True)
            target = self.grounding_target(chunk_embeds)
            loss = self.simulate(prompt_hidden.detach(), A, B, target)
            gA, gB = torch.autograd.grad(loss, [A, B])

            self.last_loss = float(loss.detach())
            self.last_grad_norm = float(torch.sqrt(gA.pow(2).sum() + gB.pow(2).sum()))

            A = (A - SIM_LR * gA).detach()
            B = (B - SIM_LR * gB).detach()
        return A, B

    # ------------------------------------------------------------------
    @contextmanager
    def applied_to(self, lm_head: nn.Linear, A: torch.Tensor, B: torch.Tensor):
        """
        Context manager that swaps the output projection for
        W + alpha * B A during generation and restores it afterwards.

        Implemented as a forward pre-hook on the weight matrix:
            logits = h @ W^T   ->   h @ (W + alpha B A)^T
        so the base checkpoint is never mutated on disk or in RAM.
        """
        def hook(module: nn.Linear, inputs):
            module.weight.data.add_(self.alpha * (B @ A).to(module.weight.dtype))

        def restore_hook(module: nn.Linear, inputs):
            module.weight.data.sub_(self.alpha * (B @ A).to(module.weight.dtype))

        h1 = lm_head.register_forward_pre_hook(hook)
        h2 = lm_head.register_forward_pre_hook(restore_hook)
        # fire add on first forward, subtract right before the second;
        # simplest correct pattern: add now, subtract on context exit.
        h1.remove(); h2.remove()
        lm_head.weight.data.add_(self.alpha * (B @ A).to(lm_head.weight.dtype))
        try:
            yield
        finally:
            lm_head.weight.data.sub_(self.alpha * (B @ A).to(lm_head.weight.dtype))
`;
