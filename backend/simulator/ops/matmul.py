from __future__ import annotations
import math
import numpy as np


def generate_matmul_schedule(
    A: np.ndarray, B: np.ndarray, grid_size: int = 8
) -> list[dict]:
    """
    Generate cycle-by-cycle dataflow schedule for C = A @ B on Intel NPU.

    REVISED: Granular step-by-step execution for clarity.
    Each cycle shows ONE action: data transfer OR multiply OR accumulate.

    Dataflow model (Intel NPU):
      - Mesh network: PEs connected to neighbors (up, down, left, right)
      - Data moves hop-by-hop through the mesh
      - Output-stationary: accumulator stays in PE until K steps complete

    Returns list of cycle descriptors consumed by CycleSimulator.
    """
    M, K = A.shape
    _K, N = B.shape
    assert K == _K, f"Shape mismatch: A({M},{K}) @ B({_K},{N})"
    assert M <= grid_size, f"M={M} exceeds grid rows ({grid_size})"
    assert N <= grid_size, f"N={N} exceeds grid cols ({grid_size})"

    schedule: list[dict] = []

    # ── Phase 0: DMA load A and B into on-chip SRAM ──────────────────────
    a_bytes = A.nbytes
    b_bytes = B.nbytes
    dma_latency = max(4, (a_bytes + b_bytes) // 32)

    for c in range(dma_latency):
        progress = (c + 1) / dma_latency
        dma_transfers = []
        if c == 0:
            dma_transfers.append({
                "source": "DRAM",
                "dest": "SRAM",
                "buffer_name": "A_tile",
                "bytes": a_bytes,
                "label": f"A[0:{M}, 0:{K}]"
            })
            dma_transfers.append({
                "source": "DRAM",
                "dest": "SRAM",
                "buffer_name": "B_tile",
                "bytes": b_bytes,
                "label": f"B[0:{K}, 0:{N}]"
            })
        schedule.append(
            {
                "phase": "load",
                "description": f"DMA: loading A ({M}×{K}) and B ({K}×{N}) from DRAM→SRAM  [{c+1}/{dma_latency} cycles]",
                "pe_instructions": {},
                "interconnect_flows": [],
                "dma_active": True,
                "dma_progress": round(progress, 3),
                "dma_transfers": dma_transfers,
                "k_step": None,
                "action_type": "dma_load",
            }
        )

    # ── Phase 1: Compute (K cycles) ───────────────────────────────────────
    # Intel NPU dataflow: compiler pre-routes operands via mesh.
    # Each k-step: all active PE[i,j] simultaneously receive A[i,k] and B[k,j].
    for k in range(K):
        pe_instructions: dict[tuple, dict] = {}
        flows: list[dict] = []

        for i in range(M):
            for j in range(N):
                a_val = float(A[i, k])
                b_val = float(B[k, j])
                pe_instructions[(i, j)] = {
                    "instruction": "MAC",
                    "reg_a": round(a_val, 6),
                    "reg_b": round(b_val, 6),
                }
                flows.append(
                    {
                        "src_type": "sram_a",
                        "src": [i, -1],
                        "dst": [i, j],
                        "value": round(a_val, 6),
                        "flow_type": "activation",
                        "label": f"A[{i}][{k}]",
                    }
                )
                flows.append(
                    {
                        "src_type": "sram_b",
                        "src": [-1, j],
                        "dst": [i, j],
                        "value": round(b_val, 6),
                        "flow_type": "weight",
                        "label": f"B[{k}][{j}]",
                    }
                )

        schedule.append(
            {
                "phase": "compute",
                "description": f"Compute k={k}: All {M}×{N} PEs fire MAC simultaneously (A[:,{k}] × B[{k},:])",
                "pe_instructions": pe_instructions,
                "interconnect_flows": flows,
                "dma_active": False,
                "dma_progress": 1.0,
                "k_step": k,
                "action_type": "mac",
                "partial_sum": True,  # Mark as partial sum during compute
            }
        )

    # ── Phase 2: Writeback (1 cycle) ───────────────────────────────────────
    # All PEs write their final accumulators to SRAM output buffer simultaneously
    pe_instructions_wb: dict[tuple, dict] = {}
    wb_flows: list[dict] = []
    for i in range(M):
        for j in range(N):
            pe_instructions_wb[(i, j)] = {
                "instruction": "STORE",
                "reg_a": None,
                "reg_b": None,
            }
            wb_flows.append(
                {
                    "src_type": "pe",
                    "src": [i, j],
                    "dst": "sram_out",
                    "value": None,
                    "flow_type": "final_output",
                    "label": f"C[{i}][{j}]",
                }
            )

    schedule.append(
        {
            "phase": "writeback",
            "description": f"Writeback: All {M}×{N} PEs write final results to SRAM output buffer simultaneously",
            "pe_instructions": pe_instructions_wb,
            "interconnect_flows": wb_flows,
            "dma_active": False,
            "dma_progress": 1.0,
            "dma_transfers": [],
            "k_step": None,
            "action_type": "writeback",
            "final_output": True,  # Mark as final output
        }
    )

    # ── Phase 3: DMA output ───────────────────────────────────────────────
    out_bytes = M * N * 4
    dma_out_latency = max(1, out_bytes // 32)
    for c in range(dma_out_latency):
        progress = (c + 1) / dma_out_latency
        dma_transfers = []
        if c == 0:
            dma_transfers.append({
                "source": "SRAM",
                "dest": "DRAM",
                "buffer_name": "output_tile",
                "bytes": out_bytes,
                "label": f"C[0:{M}, 0:{N}]"
            })
        schedule.append(
            {
                "phase": "store",
                "description": f"DMA: output buffer ({M}×{N}) → DRAM  [{c+1}/{dma_out_latency} cycles]",
                "pe_instructions": {},
                "interconnect_flows": [],
                "dma_active": True,
                "dma_progress": round(progress, 3),
                "dma_transfers": dma_transfers,
                "k_step": None,
                "action_type": "dma_store",
            }
        )

    return schedule
