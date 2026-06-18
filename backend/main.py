from __future__ import annotations
import json
from typing import Optional, Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from simulator.engine import CycleSimulator

app = FastAPI(title="Intel NPU Visualization API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_trace_store: dict[str, list[dict]] = {}


# ── Request models ─────────────────────────────────────────────────────────────

class MatmulRequest(BaseModel):
    A: list[list[float]] = Field(
        default=None, description="Matrix A (M×K). Defaults to random 4×4."
    )
    B: list[list[float]] = Field(
        default=None, description="Matrix B (K×N). Defaults to random 4×4."
    )


class Conv2DRequest(BaseModel):
    input_data: list[list[list[float]]] = Field(
        default=None, description="Input tensor (C_in, H, W). Defaults to random (1,8,8)."
    )
    weights: list[list[list[list[float]]]] = Field(
        default=None, description="Weights (C_out, C_in, kH, kW). Defaults to random (4,1,3,3)."
    )
    stride: int = 1
    padding: int = 0


class AttentionRequest(BaseModel):
    Q: list[list[float]] = Field(
        default=None, description="Query matrix (seq_len, d_k). Defaults to random 4×4."
    )
    K: list[list[float]] = Field(
        default=None, description="Key matrix (seq_len, d_k). Defaults to random 4×4."
    )
    V: list[list[float]] = Field(
        default=None, description="Value matrix (seq_len, d_v). Defaults to random 4×4."
    )


class LLMRequest(BaseModel):
    text: str = Field(default="Hi", description="Input prompt text.")
    max_new_tokens: int = Field(default=2, ge=1, le=8, description="Tokens to generate (1-8).")
    d_model: int = Field(default=64, ge=16, le=128, description="Model hidden dim.")
    n_heads: int = Field(default=4, ge=1, le=8, description="Attention heads.")
    mlp_hidden: int = Field(default=256, ge=16, le=512, description="MLP inner dim.")
    vocab_size: int = Field(default=256, ge=64, le=1024, description="Vocab size.")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _default_matrix(rows: int, cols: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-2.0, 2.0, (rows, cols)).astype(np.float32).round(3)


def _to_np(data: Optional[list], *shape, seed: int = 42) -> np.ndarray:
    if data is None:
        return _default_matrix(*shape, seed=seed)
    return np.array(data, dtype=np.float32)


def _store_trace(sim_id: str, trace: list[dict]) -> None:
    _trace_store[sim_id] = trace
    if len(_trace_store) > 20:
        oldest = next(iter(_trace_store))
        del _trace_store[oldest]


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "service": "Intel NPU Visualization API"}


@app.get("/api/ops")
def list_ops():
    return {
        "ops": [
            {
                "id": "matmul",
                "name": "Matrix Multiplication",
                "description": "C = A × B  — output-stationary dataflow, all PEs fire per k-step",
            },
            {
                "id": "conv2d",
                "name": "Convolution (Conv2D)",
                "description": "Direct conv via im2col → matmul on PE array",
            },
            {
                "id": "attention",
                "name": "Scaled Dot-Product Attention",
                "description": "Attention(Q,K,V) = softmax(QK^T/√d_k)V — three phases on NPU",
            },
            {
                "id": "llm",
                "name": "LLM Forward Pass (1-layer transformer)",
                "description": "Tokenize → Embed → LayerNorm → QKV → MHA → MLP → Output, with KV-cache, autoregressive",
            },
        ]
    }


@app.post("/api/simulate/matmul")
def simulate_matmul(req: MatmulRequest):
    A = _to_np(req.A, 4, 4)
    B = _to_np(req.B, 4, 4, seed=7)

    if A.ndim != 2 or B.ndim != 2:
        raise HTTPException(400, "A and B must be 2-D matrices")
    if A.shape[1] != B.shape[0]:
        raise HTTPException(400, f"Shape mismatch: A{A.shape} @ B{B.shape}")
    M, K = A.shape
    _, N = B.shape
    if M > 8 or N > 8:
        raise HTTPException(400, "Matrix rows/cols must be ≤ 8 (PE grid limit)")

    sim = CycleSimulator()
    sim_id, trace = sim.run_matmul(A, B)
    _store_trace(sim_id, trace)

    return {
        "simulation_id": sim_id,
        "total_cycles": len(trace),
        "op": "matmul",
        "shape": {"M": int(M), "K": int(K), "N": int(N)},
        "A": A.tolist(),
        "B": B.tolist(),
        "expected_output": (A @ B).tolist(),
    }


@app.post("/api/simulate/conv2d")
def simulate_conv2d(req: Conv2DRequest):
    try:
        if req.input_data is None:
            rng = np.random.default_rng(42)
            inp = rng.uniform(0, 1, (1, 8, 8)).astype(np.float32).round(3)
        else:
            inp = np.array(req.input_data, dtype=np.float32)

        if req.weights is None:
            rng = np.random.default_rng(7)
            wts = rng.uniform(-1, 1, (4, 1, 3, 3)).astype(np.float32).round(3)
        else:
            wts = np.array(req.weights, dtype=np.float32)

        sim = CycleSimulator()
        sim_id, trace = sim.run_conv2d(inp, wts, req.stride, req.padding)
        _store_trace(sim_id, trace)

        # Compute im2col matrices for visualization
        from simulator.ops.conv2d import im2col
        C_in, H, W = inp.shape
        C_out, _C_in, kH, kW = wts.shape
        H_out = (H + 2 * req.padding - kH) // req.stride + 1
        W_out = (W + 2 * req.padding - kW) // req.stride + 1

        col_matrix, patch_sequence = im2col(inp, kH, kW, req.stride, req.padding)
        weights_mat = wts.reshape(C_out, C_in * kH * kW)

        # Tile for PE grid
        tile_M = min(C_out, 8)
        tile_N = min(H_out * W_out, 8)
        tile_K = min(C_in * kH * kW, 8)

        A_tile = weights_mat[:tile_M, :tile_K].astype(np.float32)
        B_tile = col_matrix[:tile_K, :tile_N].astype(np.float32)
        C_tile = (A_tile @ B_tile).astype(np.float32)

    except Exception as e:
        raise HTTPException(500, f"Conv2D simulation failed: {str(e)}")

    return {
        "simulation_id": sim_id,
        "total_cycles": len(trace),
        "op": "conv2d",
        "input_shape": list(inp.shape),
        "weight_shape": list(wts.shape),
        "A": A_tile.tolist(),
        "B": B_tile.tolist(),
        "expected_output": C_tile.tolist(),
        "patch_sequence": patch_sequence,
        "im2col_matrix": col_matrix.tolist(),
        "weights_matrix": weights_mat.tolist(),
    }


@app.post("/api/simulate/attention")
def simulate_attention(req: AttentionRequest):
    Q = _to_np(req.Q, 4, 4)
    K = _to_np(req.K, 4, 4, seed=11)
    V = _to_np(req.V, 4, 4, seed=17)

    if Q.shape != K.shape:
        raise HTTPException(400, "Q and K must have same shape")
    if Q.shape[0] != V.shape[0]:
        raise HTTPException(400, "Q/K seq_len must equal V seq_len")
    if Q.shape[0] > 8:
        raise HTTPException(400, "seq_len must be ≤ 8")

    sim = CycleSimulator()
    sim_id, trace = sim.run_attention(Q, K, V)
    _store_trace(sim_id, trace)

    return {
        "simulation_id": sim_id,
        "total_cycles": len(trace),
        "op": "attention",
        "shapes": {
            "Q": list(Q.shape),
            "K": list(K.shape),
            "V": list(V.shape),
        },
    }


@app.post("/api/simulate/llm")
def simulate_llm(req: LLMRequest):
    try:
        sim = CycleSimulator()
        sim_id, trace, summary = sim.run_llm(
            text=req.text,
            max_new_tokens=req.max_new_tokens,
            d_model=req.d_model,
            n_heads=req.n_heads,
            mlp_hidden=req.mlp_hidden,
            vocab_size=req.vocab_size,
        )
        _store_trace(sim_id, trace)
    except AssertionError as e:
        raise HTTPException(400, f"Invalid LLM config: {e}")
    except Exception as e:
        raise HTTPException(500, f"LLM simulation failed: {e}")

    return {
        "simulation_id": sim_id,
        "total_cycles": len(trace),
        "op": "llm",
        "summary": summary,
    }


@app.get("/api/simulation/{sim_id}")
def get_simulation(sim_id: str):
    if sim_id not in _trace_store:
        raise HTTPException(404, f"Simulation '{sim_id}' not found")
    trace = _trace_store[sim_id]
    return {
        "simulation_id": sim_id,
        "total_cycles": len(trace),
        "trace": trace,
    }


@app.get("/api/simulation/{sim_id}/cycle/{cycle}")
def get_cycle(sim_id: str, cycle: int):
    if sim_id not in _trace_store:
        raise HTTPException(404, f"Simulation '{sim_id}' not found")
    trace = _trace_store[sim_id]
    if cycle < 0 or cycle >= len(trace):
        raise HTTPException(400, f"Cycle {cycle} out of range [0, {len(trace)-1}]")
    return trace[cycle]
