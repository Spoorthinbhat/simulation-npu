"""
Shared helpers for LLM pipeline ops.

Every LLM schedule entry follows the same conventions as the existing
matmul/attention schedule: a list of dicts each representing ONE simulator
cycle.  The fields below extend the existing schema with LLM-specific
metadata that propagates through `engine._execute_cycle` into the snapshot
`extra` dict, so the frontend can render the right component.

LLM-specific fields on a schedule entry:
  - llm_stage      : 'tokenize' | 'embed' | 'layernorm' | 'qkv_proj' |
                     'attention' | 'output_proj' | 'mlp_linear1' |
                     'mlp_gelu' | 'mlp_linear2' | 'residual' |
                     'output_logits' | 'argmax' | 'detokenize'
  - layer_idx      : transformer layer index (int)
  - token_idx      : index of the token being generated (int)
  - head_idx       : which attention head (int or None)
  - kv_cache_size  : number of tokens currently in KV cache (int)
  - llm_meta       : per-stage dict with values to display (free-form)
"""

from __future__ import annotations
from typing import Any, Optional
import numpy as np


def make_cycle(
    phase: str,
    description: str,
    *,
    llm_stage: str,
    layer_idx: int = 0,
    token_idx: int = 0,
    head_idx: Optional[int] = None,
    kv_cache_size: int = 0,
    llm_meta: Optional[dict[str, Any]] = None,
    pe_instructions: Optional[dict] = None,
    dma_active: bool = False,
    dma_progress: float = 1.0,
    dma_transfers: Optional[list[dict]] = None,
    interconnect_flows: Optional[list[dict]] = None,
    k_step: Optional[int] = None,
    action_type: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict:
    """Construct a fully-populated schedule entry."""
    entry: dict[str, Any] = {
        "phase": phase,
        "description": description,
        "pe_instructions": pe_instructions or {},
        "interconnect_flows": interconnect_flows or [],
        "dma_active": dma_active,
        "dma_progress": dma_progress,
        "dma_transfers": dma_transfers or [],
        "k_step": k_step,
        "action_type": action_type,
        "llm_stage": llm_stage,
        "layer_idx": layer_idx,
        "token_idx": token_idx,
        "head_idx": head_idx,
        "kv_cache_size": kv_cache_size,
        "llm_meta": llm_meta or {},
    }
    if extra:
        entry.update(extra)
    return entry


def dma_cycles(
    *,
    label: str,
    bytes_: int,
    src: str = "DRAM",
    dst: str = "SRAM",
    buffer_name: str = "buf",
    bandwidth: int = 32,
    min_cycles: int = 2,
    fixed_cycles: Optional[int] = None,
    llm_stage: str,
    layer_idx: int = 0,
    token_idx: int = 0,
    head_idx: Optional[int] = None,
    kv_cache_size: int = 0,
    llm_meta: Optional[dict[str, Any]] = None,
) -> list[dict]:
    """
    Generate DMA-load cycles with progress bar.  Models bandwidth-bound
    transfers from DRAM↔SRAM.

    If `fixed_cycles` is given, bandwidth math is bypassed (good for compact
    visualization mode).
    """
    if fixed_cycles is not None:
        latency = max(1, fixed_cycles)
    else:
        latency = max(min_cycles, bytes_ // bandwidth)
    out: list[dict] = []
    for c in range(latency):
        progress = (c + 1) / latency
        transfers = []
        if c == 0:
            transfers.append(
                {
                    "source": src,
                    "dest": dst,
                    "buffer_name": buffer_name,
                    "bytes": bytes_,
                    "label": label,
                }
            )
        out.append(
            make_cycle(
                phase="load" if dst == "SRAM" else "store",
                description=f"DMA {src}→{dst}: {label} [{c+1}/{latency}]",
                llm_stage=llm_stage,
                layer_idx=layer_idx,
                token_idx=token_idx,
                head_idx=head_idx,
                kv_cache_size=kv_cache_size,
                llm_meta=llm_meta,
                dma_active=True,
                dma_progress=round(progress, 3),
                dma_transfers=transfers,
                action_type="dma_load" if dst == "SRAM" else "dma_store",
            )
        )
    return out


def tile_gemm_schedule(
    A: np.ndarray,
    B: np.ndarray,
    *,
    llm_stage: str,
    label: str,
    layer_idx: int = 0,
    token_idx: int = 0,
    head_idx: Optional[int] = None,
    kv_cache_size: int = 0,
    grid_size: int = 8,
    skip_dma: bool = False,
    llm_meta_extra: Optional[dict[str, Any]] = None,
    compact_k: bool = True,
) -> list[dict]:
    """
    Generate a tiled GEMM schedule for arbitrary A[M,K] @ B[K,N].
    Splits M, N into 8-tiles. K-dim is consumed in one pass per tile (assumes
    K ≤ 64; chunked into ceil(K/8) K-tiles).

    Each tile generates: load-A-tile + load-B-tile + K compute cycles + writeback.
    """
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, f"GEMM dim mismatch: A({M},{K}) @ B({K2},{N})"

    G = grid_size
    out: list[dict] = []

    m_tiles = (M + G - 1) // G
    n_tiles = (N + G - 1) // G
    k_tiles = (K + G - 1) // G
    total_tiles = m_tiles * n_tiles

    base_meta = {
        "M": int(M),
        "K": int(K),
        "N": int(N),
        "tiles": {"m": m_tiles, "n": n_tiles, "k": k_tiles},
        "label": label,
    }
    if llm_meta_extra:
        base_meta.update(llm_meta_extra)

    tile_idx = 0
    for mt in range(m_tiles):
        for nt in range(n_tiles):
            tile_idx += 1
            m0 = mt * G
            m1 = min((mt + 1) * G, M)
            n0 = nt * G
            n1 = min((nt + 1) * G, N)
            tm = m1 - m0
            tn = n1 - n0

            tile_meta = {
                **base_meta,
                "tile_idx": tile_idx,
                "tile_total": total_tiles,
                "tile_row": mt,
                "tile_col": nt,
                "tile_shape": [tm, tn],
            }

            if not skip_dma:
                out.extend(
                    dma_cycles(
                        label=f"{label} tile[{mt},{nt}] A({tm}×{K}) + B({K}×{tn})",
                        bytes_=(tm * K + K * tn) * 4,
                        buffer_name=f"{label}_tile",
                        fixed_cycles=2 if compact_k else None,
                        min_cycles=2,
                        llm_stage=llm_stage,
                        layer_idx=layer_idx,
                        token_idx=token_idx,
                        head_idx=head_idx,
                        kv_cache_size=kv_cache_size,
                        llm_meta=tile_meta,
                    )
                )

            # Compute body.  Two granularities supported:
            #  - compact_k=True : ONE compute cycle per tile, summarizing the
            #    full K-loop (cycle count remains tractable).  PE registers
            #    show the FIRST k value as representative; meta lists all K.
            #  - compact_k=False: one cycle per k step (cycle-accurate MAC).
            if compact_k:
                # Pre-compute output tile so PE accumulators reflect final state.
                C_tile = (A[m0:m1, :] @ B[:, n0:n1]).astype(np.float32)
                pe_instr: dict[tuple, dict] = {}
                for i in range(tm):
                    for j in range(tn):
                        pe_instr[(i, j)] = {
                            "instruction": "MAC",
                            "reg_a": round(float(A[m0 + i, 0]), 6),
                            "reg_b": round(float(B[0, n0 + j]), 6),
                        }
                out.append(
                    make_cycle(
                        phase="compute",
                        description=f"[{llm_stage}] {label} tile[{mt},{nt}]: {tm}×{tn} PEs perform K={K} MACs (compact view)",
                        llm_stage=llm_stage,
                        layer_idx=layer_idx,
                        token_idx=token_idx,
                        head_idx=head_idx,
                        kv_cache_size=kv_cache_size,
                        llm_meta={
                            **tile_meta,
                            "k_total": int(K),
                            "compact": True,
                            "C_tile_preview": [
                                [round(float(C_tile[i, j]), 4) for j in range(min(tn, 4))]
                                for i in range(min(tm, 4))
                            ],
                        },
                        pe_instructions=pe_instr,
                        k_step=0,
                        action_type="mac",
                        extra={"partial_sum": True},
                    )
                )
            else:
                for kt in range(k_tiles):
                    k0 = kt * G
                    k1 = min((kt + 1) * G, K)
                    for k in range(k0, k1):
                        pe_instr: dict[tuple, dict] = {}
                        for i in range(tm):
                            for j in range(tn):
                                pe_instr[(i, j)] = {
                                    "instruction": "MAC",
                                    "reg_a": round(float(A[m0 + i, k]), 6),
                                    "reg_b": round(float(B[k, n0 + j]), 6),
                                }
                        out.append(
                            make_cycle(
                                phase="compute",
                                description=f"[{llm_stage}] {label} tile[{mt},{nt}] k={k}: {tm}×{tn} PEs MAC",
                                llm_stage=llm_stage,
                                layer_idx=layer_idx,
                                token_idx=token_idx,
                                head_idx=head_idx,
                                kv_cache_size=kv_cache_size,
                                llm_meta={**tile_meta, "k": int(k)},
                                pe_instructions=pe_instr,
                                k_step=k,
                                action_type="mac",
                                extra={"partial_sum": True},
                            )
                        )

            # Writeback for this tile
            wb_instr: dict[tuple, dict] = {}
            for i in range(tm):
                for j in range(tn):
                    wb_instr[(i, j)] = {
                        "instruction": "STORE",
                        "reg_a": None,
                        "reg_b": None,
                    }
            out.append(
                make_cycle(
                    phase="writeback",
                    description=f"[{llm_stage}] {label} tile[{mt},{nt}]: writeback {tm}×{tn} PEs",
                    llm_stage=llm_stage,
                    layer_idx=layer_idx,
                    token_idx=token_idx,
                    head_idx=head_idx,
                    kv_cache_size=kv_cache_size,
                    llm_meta=tile_meta,
                    pe_instructions=wb_instr,
                    action_type="writeback",
                    extra={"final_output": True},
                )
            )

    return out
