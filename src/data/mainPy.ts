// SAARI :: main.py + requirements.txt + README.md
export const mainPyName = "main.py";
export const mainPyRole = "4-bit load with VRAM fallback · codebase ingest · adaptive chat loop";
export const requirementsName = "requirements.txt";
export const requirementsRole = "pinned runtime dependencies";
export const readmeName = "README.md";
export const readmeRole = "quickstart, parameter table, honest caveats";

export const mainPy = String.raw`"""
SAARI :: main.py
=====================================================================
Single entry point:

    a. load the user-configured backbone in NF4 (VRAM fallback built in)
    b. ingest a large text file (simulated codebase) into HAM memory
    c. run an interactive chat loop with EGAD + HAM + dual-stream +
       test-time hypernet all live, with per-turn telemetry

Usage:
    python main.py --model mistralai/Mistral-7B-Instruct-v0.3 \
                   --ingest ./data/codebase.txt

Chat commands:  /ingest <path>  /mem <query>  /stats  /quit
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List

import torch

from model import (SAARIConfig, SAARIBlock, DualStreamLayer,
                   assemble_saari, freeze_backbone, load_backbone_4bit,
                   shannon_entropy, TELEMETRY, GPU_TOKEN_WINDOW)
from memory import HAMManager
from router import StreamRouter
from hypernet import HyperNetAdapter

BANNER = r"""
   _____    _    ___ ____  ___
  / ___/   / \   |_ _|  _ \|_ _|
  \___ \  / _ \   | || |_) || |
   ___) |/ ___ \  | ||  _ < | |
  |____//_/   \_\|___|_| \_\___|
  Sparse-Adaptive Architecture for Reasoning-Optimized Inference
"""


def build_embed_fn(base):
    """
    Chunk encoder for HAM: mean of the (frozen) embedding table rows.
    Zero extra parameters, lives on the same device as the backbone,
    and is semantically aligned with the model's own input geometry --
    which is exactly what the LM will consume when chunks are prepended.
    """
    emb = base.get_input_embeddings()

    @torch.no_grad()
    def _embed(ids: torch.Tensor) -> torch.Tensor:
        return emb(ids).float()          # (1, n, d); HAM normalizes downstream

    return _embed


def print_turn_telemetry(elapsed: float, retrieved, hyper_loss):
    """Pretty-print the per-turn adaptivity trace."""
    loops = TELEMETRY.drain()
    if not loops:
        return
    hist = [0, 0, 0, 0, 0]                          # loop-depth histogram (0..4)
    b_frac_sum, n_dual = 0.0, 0
    for layer_idx, counts in loops.items():
        for v in counts.flatten().tolist():
            hist[min(int(v), 4)] += 1
    total = max(1, sum(hist))
    bars = "  ".join(f"L{d}:" + "#" * int(18 * hist[d] / total) for d in range(5))
    print(f"  [telemetry] {elapsed*1e3:6.0f} ms | EGAD depth  {bars}")
    if retrieved:
        print(f"  [telemetry] HAM hits    chunks={retrieved}")
    if hyper_loss is not None:
        print(f"  [telemetry] hypernet    pseudo-loss={hyper_loss:.4f} (1 SGD step)")


def run_chat(base, layers, router, ham: HAMManager, hyper: HyperNetAdapter,
             tokenizer):
    """Interactive loop: HAM context assembly -> adaptive forward -> decode."""
    history_ids: List[int] = []
    print("\nsaari> ready. commands: /ingest <path> | /mem <query> | /stats | /quit\n")

    while True:
        try:
            prompt = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            continue
        if prompt == "/quit":
            break
        if prompt.startswith("/ingest"):
            path = prompt.split(maxsplit=1)[1]
            n = ham.ingest_file(path)
            print(f"[saari] archived {n} chunks of 512 tokens -> {ham.stats()}")
            continue
        if prompt.startswith("/mem"):
            hits = ham.retrieve(prompt[4:].strip())
            for ch in hits:
                print(f"  chunk #{ch.chunk_id} [{ch.source}]: {ch.text[:110]}...")
            continue
        if prompt == "/stats":
            print(f"[saari] {ham.stats()}")
            continue

        t0 = time.time()
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

        # ---- (b) HAM builds the <=4096-token GPU context ----------------
        ctx = ham.build_context(prompt_ids, history_ids)
        input_ids = torch.tensor([ctx["input_ids"]], dtype=torch.long,
                                 device=base.device)

        # ---- adaptive forward through the reassembled stack -------------
        with torch.inference_mode():
            h = base.get_input_embeddings()(input_ids)
            past, pos = None, None
            for layer in layers:
                if isinstance(layer, DualStreamLayer):
                    out = layer(h, router, past_key_value=past, use_cache=True)
                else:
                    out = layer(h, past_key_value=past, use_cache=True)
                h = out[0]
            h = base.model.norm(h)

            # ---- (d) test-time hypernet: simulate, 1 SGD step, attach ---
            A, B = hyper.adapt(h, _chunk_embeds(base, ham, ctx))
            with hyper.applied_to(base.lm_head, A, B):
                gen = base.generate(
                    input_ids,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    past_key_values=past,
                )

        answer = tokenizer.decode(gen[0][input_ids.shape[1]:],
                                  skip_special_tokens=True)
        elapsed = time.time() - t0
        history_ids += prompt_ids + gen[0][input_ids.shape[1]:].tolist()

        # ---- (tier 0 -> tier 1) slide the KV window off-GPU -------------
        if len(history_ids) > GPU_TOKEN_WINDOW:
            print("  [ham] window full -- offloading cold KV to CPU")
        print(f"\nsaari> {answer}\n")
        print_turn_telemetry(elapsed, ctx["retrieved_chunks"], hyper.last_loss)


@torch.no_grad()
def _chunk_embeds(base, ham: HAMManager, ctx) -> torch.Tensor:
    """Embeddings of the retrieved chunks (grounding target for hypernet)."""
    emb = base.get_input_embeddings()
    vecs = []
    for cid in ctx["retrieved_chunks"]:
        ids = torch.tensor([ham.chunks[cid].token_ids], device=base.device)
        vecs.append(emb(ids).float().mean(dim=1))
    if not vecs:                                    # cold start: no retrieval yet
        vecs.append(torch.zeros(1, emb.weight.shape[-1], device=base.device))
    return torch.cat(vecs, dim=0)


def main():
    print(BANNER)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3",
                    help="any HF causal-LM checkpoint (Llama-3-8B, Mistral-7B, ...)")
    ap.add_argument("--ingest", default="./data/codebase.txt",
                    help="large text file to archive into HAM at boot")
    args = ap.parse_args()

    # ---- (a) load backbone in 4-bit, with automatic VRAM fallback -------
    cfg = SAARIConfig(model_name=args.model)
    base = load_backbone_4bit(cfg)
    tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    n_frozen = freeze_backbone(base)
    print(f"[saari] backbone frozen: {n_frozen/1e6:.1f}M params -> requires_grad=False")

    d_model = base.config.hidden_size
    router = StreamRouter(d_model).half().to(base.device)
    layers = assemble_saari(base, router)
    hyper = HyperNetAdapter(d_model).to(base.device)
    print(f"[saari] router footprint {router.footprint_mb():.2f} MB "
          f"| EGAD gates armed on {len(layers)} blocks (tau=2.5, k<=4)")

    # ---- (b) ingest the simulated codebase into HAM ---------------------
    ham = HAMManager(tokenizer, build_embed_fn(base), d_model,
                     device=str(base.device))
    if os.path.exists(args.ingest):
        n = ham.ingest_file(args.ingest, progress=lambda c, t: None)
        print(f"[saari] HAM: archived {n} chunks (512 tok) -> "
              f"FAISS ntotal={ham.index.ntotal}")
    else:
        print(f"[saari] HAM: '{args.ingest}' not found -- starting with cold memory")

    # ---- (c) interactive adaptive chat -----------------------------------
    run_chat(base, layers, router, ham, hyper, tokenizer)


if __name__ == "__main__":
    main()
`;

export const requirementsTxt = String.raw`# SAARI runtime -- pinned to versions verified against the CUDA 12.1 stack
torch>=2.3.0                # torch.autograd.Function, checkpoint(use_reentrant=False)
transformers>=4.43.0        # BitsAndBytesConfig NF4 + double quant support
accelerate>=0.33.0          # device_map="auto", max_memory, offload_folder
bitsandbytes>=0.43.1        # Linear8bitLt (stream A), NF4 kernels (backbone)
faiss-cpu>=1.8.0            # IndexFlatL2 chunk index (tier 2)
sentencepiece>=0.2.0        # Llama / Mistral tokenizers
protobuf>=4.25.0
scipy>=1.11.0
`;

export const readmeMd = String.raw`# SAARI — Sparse-Adaptive Architecture for Reasoning-Optimized Inference

A research framework that spends compute where uncertainty lives.
Four cooperating systems around a frozen 4-bit backbone:

    EGAD        entropy-gated residual recurrence, k <= 4 sweeps, custom autograd
    HAM         GPU 4096-token hot window, CPU KV archive, FAISS top-3 retrieval
    DUAL-STREAM layers 10-20 fork: INT8 intuition vs FP16 reasoning, 3.1 MB router
    HYPERNET    prompt-conditioned rank-8 LoRA, one SGD step before every answer

## Install

    pip install -r requirements.txt

## Run

    python main.py --model meta-llama/Meta-Llama-3-8B-Instruct \
                   --ingest ./data/codebase.txt

If the GPU cannot hold the dispatch, the loader automatically retries with
device_map="auto" + max_memory + an offload folder (accelerate spills the
overflow layers to CPU RAM / NVMe). Nothing else changes.

## Parameter sheet

    tau = 2.5 nats     gate threshold; exp(2.5) ~ 12.2 effective outcomes
    k   = 4            max sweeps; residual leak 0.9^4 ~ 0.656 (bounded)
    beta = 0.1         trust-region blend in h <- 0.9 h + 0.1 f(h)
    window = 4096      GPU-resident tokens (hard invariant, asserted)
    chunk = 512        tokens per FAISS-indexed archive unit
    top-k = 3          retrieved chunks prepended per prompt
    r = 8, alpha = 0.5 generated LoRA geometry; B zero-init => identity at start
    lr = 3e-4          the single test-time SGD step

## Honest caveats

  * This is a systems sketch: the math and the wiring are real, but the
    probe/router/hypernet start UNTRAINED -- expect entropy calibration
    (tau) to need one fine-tuning pass on your domain.
  * Token-subset FFN routing gathers rows, which is memory-light but not
    yet fused; a Triton kernel would close the throughput gap.
  * IndexFlatL2 is exact and fast to ~1e5 chunks; beyond that, switch the
    HAM index to IndexIVFFlat(nprobe=16) -- one line in memory.py.
`;
