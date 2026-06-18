from __future__ import annotations
import math
import numpy as np
from .matmul import generate_matmul_schedule


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def generate_attention_schedule(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    grid_size: int = 8,
) -> list[dict]:
    """
    Generate cycle-by-cycle schedule for scaled dot-product attention.

    Attention(Q,K,V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    Q: (seq_len, d_k)
    K: (seq_len, d_k)
    V: (seq_len, d_v)

    Three hardware phases on Intel NPU dataflow:
      Phase A: QK^T matmul
      Phase B: softmax (sequential, approximated as 1 cycle per row)
      Phase C: scores @ V matmul
    """
    seq_len, d_k = Q.shape
    _seq_len, d_v = V.shape
    assert Q.shape == K.shape
    assert seq_len == _seq_len

    scale = 1.0 / math.sqrt(d_k)

    tile_seq = min(seq_len, grid_size)
    tile_dk = min(d_k, grid_size)
    tile_dv = min(d_v, grid_size)

    Q_tile = Q[:tile_seq, :tile_dk].astype(np.float32)
    K_tile = K[:tile_seq, :tile_dk].astype(np.float32)
    V_tile = V[:tile_seq, :tile_dv].astype(np.float32)

    schedule: list[dict] = []

    # ── Phase A: QK^T (computed as row-to-row dot products) ─────────────────
    # For attention, we compute Grid[i][j] = dot_product(Q[i], K[j])
    # This is mathematically equivalent to Q @ K^T
    # 
    # In NPU hardware:
    # - At k-step k, PE[i][j] receives Q[i][k] and K[j][k]
    # - PE[i][j] accumulates: score[i][j] += Q[i][k] * K[j][k]
    # - This is a row-to-row dot product (not row-to-column like standard matmul)
    #
    # To achieve this with the standard matmul schedule generator,
    # we MUST transpose K so that K^T[k][j] = K[j][k]
    # Then the schedule generator will route K^T[k][j] to PE[i][j],
    # which is exactly K[j][k] - the j-th row of K at position k
    
    qk_scores = np.zeros((tile_seq, tile_seq), dtype=np.float32)
    for i in range(tile_seq):
        for j in range(tile_seq):
            # Compute dot product: Q[i] · K[j]
            qk_scores[i][j] = np.dot(Q_tile[i], K_tile[j])
    
    qk_scores = qk_scores * scale
    
    # Generate schedule for QK computation using matmul schedule generator
    # We MUST pass K^T so that the schedule routes K[j][k] to PE[i][j]
    # This achieves row-to-row dot product: PE[i][j] gets Q[i][k] and K[j][k]
    KT = K_tile.T
    qkt_schedule = generate_matmul_schedule(Q_tile, KT, grid_size)
    for step in qkt_schedule:
        step["attention_phase"] = "QK_T"
        step["description"] = f"[Attention Phase A: Q@K^T (row-dot-product)] " + step.get("description", "")
        if "dma_transfers" not in step:
            step["dma_transfers"] = []
    schedule.extend(qkt_schedule)

    # ── Softmax annotation cycle (Dedicated Softmax Unit) ───────────────────
    # In modern NPU hardware, softmax is computed in a DEDICATED SOFTMAX UNIT
    # This unit operates independently from the PE array, in parallel
    # 
    # Softmax Unit Pipeline (4 sub-steps per row):
    #   1. Find max per row (reduction)
    #   2. Compute exp(score - max) for numerical stability
    #   3. Sum all exp values per row (reduction)
    #   4. Normalize: exp_val / sum_exp
    #
    # Pipelined execution: 7 total cycles for 4 rows
    # Cycle N: Row (N-1) in Step (N-1), Row (N-2) in Step N, etc.
    # The PE array can continue with other operations while softmax unit works
    
    scores_softmax = softmax(qk_scores)
    
    # Pre-calculate all intermediate values for all rows
    row_data = []
    for row in range(tile_seq):
        row_scores = qk_scores[row]
        max_val = float(np.max(row_scores))
        scores_minus_max = row_scores - max_val
        exp_vals = np.exp(scores_minus_max)
        sum_exp = float(np.sum(exp_vals))
        normalized = exp_vals / sum_exp
        row_data.append({
            'row_scores': row_scores,
            'max_val': max_val,
            'scores_minus_max': scores_minus_max,
            'exp_vals': exp_vals,
            'sum_exp': sum_exp,
            'normalized': normalized,
        })
    
    # Generate 7 pipeline cycles (4 rows + 4 steps - 1)
    # One schedule entry per pipeline cycle showing all active rows
    total_cycles = tile_seq + 4 - 1  # 7 for 4 rows
    
    for cycle in range(1, total_cycles + 1):
        # Find all (row, step) pairs active in this cycle
        active_cells = []
        for row in range(tile_seq):
            for step in range(1, 5):  # steps 1-4
                if row + step == cycle:
                    active_cells.append((row, step))
        
        # Generate ONE schedule entry per cycle with all active rows
        # Show data from the first active row (for visualization)
        if active_cells:
            first_row, first_step = active_cells[0]
            data = row_data[first_row]
            
            # Initialize all fields with None
            softmax_input_values = None
            softmax_max_value = None
            softmax_minus_max = None
            softmax_exp_values = None
            softmax_sum_value = None
            softmax_normalized = None
            softmax_values = None
            
            # Determine what data to show based on first active step
            if first_step == 1:
                description = f"[Softmax Pipeline Cycle {cycle}] {len(active_cells)} rows: Find max"
                softmax_input_values = [round(float(v), 6) for v in data['row_scores']]
                softmax_max_value = round(data['max_val'], 6)
                softmax_values = [round(float(v), 6) for v in data['row_scores']]
            elif first_step == 2:
                description = f"[Softmax Pipeline Cycle {cycle}] {len(active_cells)} rows: Subtract & Exp"
                softmax_max_value = round(data['max_val'], 6)
                softmax_minus_max = [round(float(v), 6) for v in data['scores_minus_max']]
                softmax_exp_values = [round(float(v), 6) for v in data['exp_vals']]
                softmax_values = [round(float(v), 6) for v in data['exp_vals']]
            elif first_step == 3:
                description = f"[Softmax Pipeline Cycle {cycle}] {len(active_cells)} rows: Sum Reduction"
                softmax_exp_values = [round(float(v), 6) for v in data['exp_vals']]
                softmax_sum_value = round(data['sum_exp'], 6)
                softmax_values = [round(float(v), 6) for v in data['exp_vals']]
            else:  # first_step == 4
                description = f"[Softmax Pipeline Cycle {cycle}] {len(active_cells)} rows: Normalize"
                softmax_sum_value = round(data['sum_exp'], 6)
                softmax_values = [round(float(v), 6) for v in data['normalized']]
                softmax_normalized = [round(float(v), 6) for v in data['normalized']]
            
            # Store active cells info for frontend
            active_cells_info = [{"row": r, "step": s} for r, s in active_cells]
            
            schedule.append(
                {
                    "phase": "compute",
                    "attention_phase": "softmax",
                    "softmax_substep": first_step,
                    "softmax_cycle": cycle,
                    "softmax_active_cells": active_cells_info,  # All active rows in this cycle
                    "description": description,
                    "pe_instructions": {},
                    "interconnect_flows": [],
                    "dma_active": False,
                    "dma_progress": 1.0,
                    "dma_transfers": [],
                    "k_step": None,
                    "softmax_row": first_row,  # Primary row for display
                    "softmax_input_values": softmax_input_values if first_step == 1 else None,
                    "softmax_max_value": softmax_max_value if first_step in [1, 2] else None,
                    "softmax_minus_max": softmax_minus_max if first_step == 2 else None,
                    "softmax_exp_values": softmax_exp_values if first_step in [2, 3] else None,
                    "softmax_sum_value": softmax_sum_value if first_step in [3, 4] else None,
                    "softmax_values": softmax_values,
                    "softmax_normalized": softmax_normalized if first_step == 4 else None,
                    "softmax_unit_active": True,
                }
            )

    # ── Phase C: Attention_Weights ⊙ V (Element-wise Multiplication) ────────
    # In Attention Phase C, we compute: Output = Attention_Weights ⊙ V
    # 
    # Symbol ⊙ means element-wise multiplication (Hadamard product)
    # NOT standard matrix multiplication (which would be ×)
    #
    # NPU Hardware Dataflow (same as Phase A):
    # - At k-step k: PE[i][j] receives Attention_Weights[i][k] and V[k][j]
    # - PE[i][j] accumulates: Output[i][j] += Attention_Weights[i][k] × V[k][j]
    # - After all k-steps: Output[i][j] = Σ(Attention_Weights[i][k] × V[k][j])
    #
    # This is mathematically: Output = Attention_Weights @ V (standard matmul)
    # But conceptually it's element-wise because each row of attention weights
    # is applied to the corresponding row of V
    
    # ── Phase C: Attention_Weights ⊙ V (Parallel Execution like Phase A) ────────
    # Use the same parallel pattern as Phase A but with attention weights and V
    # Load once, compute all k-steps in parallel, then writeback once
    
    sv_schedule = generate_matmul_schedule(scores_softmax, V_tile, grid_size)
    for step in sv_schedule:
        step["attention_phase"] = "SV"
        step["description"] = f"[Attention Phase C: Parallel] " + step.get("description", "")
        if "dma_transfers" not in step:
            step["dma_transfers"] = []
    
    schedule.extend(sv_schedule)

    return schedule
