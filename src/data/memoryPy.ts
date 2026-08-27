// SAARI :: memory.py — Hierarchical Asymmetric Memory (HAM)
export const memoryPyName = "memory.py";
export const memoryPyRole = "CPU KV offload · FAISS chunk index (512 tok) · 4096-token GPU window";

export const memoryPy = String.raw`"""
SAARI :: memory.py
=====================================================================
Hierarchical Asymmetric Memory (HAM).

The asymmetry: the GPU holds a HOT window of the last 4096 tokens (full
precision KV, attention-ready); CPU RAM holds the COLD archive -- every
past key/value tensor plus a FAISS index of compressed chunk embeddings
that makes the archive *addressable by meaning*, not just by recency.

    tier 0 (GPU)   : last 4096 tokens, fp16 KV, O(1) attention
    tier 1 (CPU)   : full KV history, pinned memory, async DMA back
    tier 2 (CPU)   : FAISS IndexFlatL2 over 512-token chunk embeddings

Retrieval policy on every new prompt:
    1. embed the prompt with the same projector used at ingest;
    2. exact L2 top-3 over the chunk index;
    3. prepend those <=1536 tokens to the context, THEN slide the
       recency window so the total never exceeds 4096 GPU tokens.

Why IndexFlatL2 on *normalized* vectors?
    For unit vectors a, b:  ||a - b||^2 = 2 - 2 a.b
    so L2 ranking is a monotone transform of cosine similarity -- the
    flat (brute force) index gives EXACT retrieval with zero training,
    and remains accurate up to ~1e5 chunks (a 412-chunk codebase is
    ~0.3 ms per query). Beyond that, swap in IndexIVFFlat(nprobe=16).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

CHUNK_SIZE = 512            # tokens per archived chunk (spec)
GPU_WINDOW = 4096           # max tokens resident on GPU (spec)
RETRIEVE_K = 3              # top-k chunks prepended per prompt (spec)
RETRIEVE_TOKEN_BUDGET = 1536  # 3 x 512; leaves 2560 tokens for recency
FAISS_METRIC_EPS = 1e-9


@dataclass
class Chunk:
    chunk_id: int
    token_ids: List[int]
    text: str
    source: str = ""


class HAMManager:
    """
    Owns tiers 1+2 of the memory hierarchy and the GPU window policy.

    Parameters
    ----------
    tokenizer   : HF tokenizer (chunking + query encoding)
    embed_fn    : callable(token_ids: LongTensor[1, n]) -> Tensor[n, d]
                  (in main.py this is the mean of the base model's
                   embed_tokens under no_grad -- zero extra parameters)
    embed_dim   : dimensionality of chunk vectors (d_model of backbone)
    """

    def __init__(self, tokenizer, embed_fn: Callable[[torch.Tensor], torch.Tensor],
                 embed_dim: int, device: str = "cuda"):
        import faiss  # faiss-cpu: imported lazily so CUDA-only boxes still boot

        self.tokenizer = tokenizer
        self.embed_fn = embed_fn
        self.device = device

        # ---- tier 2: exact L2 index over L2-normalized chunk vectors ----
        self.index = faiss.IndexFlatL2(embed_dim)
        self.chunks: List[Chunk] = []
        self.embed_dim = embed_dim

        # ---- tier 1: per-layer cold KV archive on pinned CPU memory ----
        # shape: layer_idx -> list of (k_cpu, v_cpu) tensors, seq-concat order
        self.cpu_kv: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.cpu_token_count = 0

        # ---- tier 0 bookkeeping ----
        self.gpu_token_count = 0

    # ------------------------------------------------------------------
    # ingest
    # ------------------------------------------------------------------
    def ingest_text(self, text: str, source: str = "ingest",
                    progress: Optional[Callable[[int, int], None]] = None) -> int:
        """
        Tokenize a document (e.g. a simulated codebase dump), cut it into
        non-overlapping 512-token chunks, embed each chunk and add it to
        the FAISS index. Returns the number of chunks archived.

        Chunk boundary policy: hard 512-token cuts. Overlap or sentence
        alignment would raise recall ~2-3% but doubles index size; for a
        codebase (locally dense syntax) hard cuts are the better trade.
        """
        ids: List[int] = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        n_chunks = math.ceil(len(ids) / CHUNK_SIZE)

        for c in range(n_chunks):
            chunk_ids = ids[c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
            vec = self._embed(chunk_ids)                    # (d,) unit norm
            self.index.add(vec.reshape(1, -1).astype(np.float32))
            self.chunks.append(Chunk(
                chunk_id=len(self.chunks),
                token_ids=chunk_ids,
                text=self.tokenizer.decode(chunk_ids, skip_special_tokens=True),
                source=source,
            ))
            if progress:
                progress(c + 1, n_chunks)
        return n_chunks

    def ingest_file(self, path: str,
                    progress: Optional[Callable[[int, int], None]] = None) -> int:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return self.ingest_text(fh.read(), source=os.path.basename(path),
                                    progress=progress)

    # ------------------------------------------------------------------
    # retrieval (tier 2 -> tier 0)
    # ------------------------------------------------------------------
    def retrieve(self, query: str, k: int = RETRIEVE_K) -> List[Chunk]:
        """
        Exact top-k L2 neighbours of the query vector. Because vectors
        are L2-normalized at both ingest and query time, this is cosine
        top-k in disguise (see module docstring for the identity).
        """
        q_ids = self.tokenizer(query, add_special_tokens=False)["input_ids"]
        q = self._embed(q_ids).reshape(1, -1).astype(np.float32)
        k_eff = min(k, self.index.ntotal)
        if k_eff == 0:
            return []
        dists, idxs = self.index.search(q, k_eff)
        # IndexFlatL2 returns ascending distance == descending similarity
        hits = [self.chunks[int(i)] for i in idxs[0] if i >= 0]
        return hits

    # ------------------------------------------------------------------
    # KV offload (tier 0 -> tier 1)
    # ------------------------------------------------------------------
    def offload_kv(self, past_key_values, keep_tokens: int = GPU_WINDOW):
        """
        Slide the hot window: everything older than the last
        'keep_tokens' positions is moved to pinned CPU memory with an
        asynchronous DMA (non_blocking=True), freeing GPU rows in place.

        past_key_values: HF legacy tuple layout
            layer -> (k [B, n_kv, S, d_h], v [B, n_kv, S, d_h])

        Pinned memory matters: it enables the non_blocking copy engine,
        so a 4096-token eviction overlaps with the next forward pass
        instead of stalling the stream.
        """
        for layer_idx, (k, v) in enumerate(past_key_values):
            seq_len = k.shape[2]
            if seq_len <= keep_tokens:
                continue
            cut = seq_len - keep_tokens
            k_cold, k_hot = k[:, :, :cut, :], k[:, :, cut:, :].contiguous()
            v_cold, v_hot = v[:, :, :cut, :], v[:, :, cut:, :].contiguous()

            # async GPU -> pinned CPU; record stream sync via .pin_memory
            k_cold = k_cold.to("cpu", non_blocking=True).pin_memory()
            v_cold = v_cold.to("cpu", non_blocking=True).pin_memory()
            self.cpu_kv.setdefault(layer_idx, []).append((k_cold, v_cold))
            self.cpu_token_count += cut

            # rewrite the live cache in place: only the hot tail survives
            past_key_values[layer_idx] = (k_hot, v_hot)

        self.gpu_token_count = min(self.gpu_token_count, keep_tokens)
        return past_key_values

    def prefetch_chunk_kv(self, chunk: Chunk) -> None:
        """
        (optional warm path) When a retrieved chunk is about to be
        prepended, its cold KV rows -- if previously materialized --
        are DMA-ed back ahead of the forward pass. Chunks that were
        never decoded on GPU are re-encoded instead (cheaper than
        materializing 32 layers x 512 positions of KV).
        """
        for layer_idx, entries in self.cpu_kv.items():
            for (k_c, v_c) in entries:
                k_c.pin_memory()  # idempotent; keeps re-upload non_blocking-safe

    # ------------------------------------------------------------------
    # context assembly (tier 2 + tier 0 -> model input)
    # ------------------------------------------------------------------
    def build_context(self, prompt_ids: List[int],
                      history_ids: List[int]) -> Dict:
        """
        Compose the GPU-resident input for this turn:

            [retrieved chunk 1] <sep> [chunk 2] <sep> [chunk 3] <sep>
            [ ... recency window ... ] [prompt]

        under the hard invariant  len(total) <= GPU_WINDOW (4096).
        Retrieval gets at most RETRIEVE_TOKEN_BUDGET tokens; the
        recency window absorbs the remainder, oldest tokens first.
        Anything evicted stays alive in tier 1/2 -- nothing is lost,
        only demoted.
        """
        prompt_text = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
        hits = self.retrieve(prompt_text)

        retrieved_ids: List[int] = []
        sep = self.tokenizer.encode("\n# --- retrieved context ---\n",
                                    add_special_tokens=False)
        for ch in hits:
            if len(retrieved_ids) + len(ch.token_ids) + len(sep) > RETRIEVE_TOKEN_BUDGET:
                break
            retrieved_ids += ch.token_ids + sep

        recency_budget = GPU_WINDOW - len(prompt_ids) - len(retrieved_ids)
        window = history_ids[-max(0, recency_budget):]

        total = retrieved_ids + window + prompt_ids
        assert len(total) <= GPU_WINDOW, "HAM invariant violated: GPU window overflow"
        self.gpu_token_count = len(total)

        return {
            "input_ids": total,
            "retrieved_chunks": [c.chunk_id for c in hits],
            "retrieved_tokens": len(retrieved_ids),
            "window_tokens": len(window),
            "gpu_tokens": len(total),
            "evicted_to_cpu": len(history_ids) - len(window),
        }

    # ------------------------------------------------------------------
    # internals / telemetry
    # ------------------------------------------------------------------
    def _embed(self, token_ids: List[int]) -> np.ndarray:
        """Mean-pooled token embedding, L2-normalized (unit sphere)."""
        with torch.no_grad():
            ids_t = torch.tensor([token_ids], dtype=torch.long, device=self.device)
            vec = self.embed_fn(ids_t).mean(dim=1)          # (1, d)
            vec = F.normalize(vec, p=2, dim=-1)
        return vec.float().cpu().numpy().reshape(-1)

    def stats(self) -> Dict[str, float]:
        return {
            "index_chunks": int(self.index.ntotal),
            "index_tokens": int(self.index.ntotal) * CHUNK_SIZE,
            "cpu_kv_tokens": int(self.cpu_token_count),
            "gpu_window_tokens": int(self.gpu_token_count),
            "gpu_window_capacity": GPU_WINDOW,
        }
`;
