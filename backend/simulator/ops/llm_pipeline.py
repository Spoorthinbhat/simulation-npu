"""
End-to-end LLM-on-NPU schedule generator.

Simulates a single transformer layer running an autoregressive token-by-token
generation loop in cycle-accurate detail.

Pipeline (per generated token):
  1. tokenize       : input text → token ID  (or pick prev generated token)
  2. embed          : DRAM embedding-table lookup → SRAM
  3. layernorm-1    : on dedicated special-function unit
  4. q/k/v_proj     : three GEMMs, hidden = d_model
  5. kv_append      : write new token's K, V to KV-cache region in SRAM
  6. attention      : multi-head softmax(QK^T / √dk) V across cached tokens
  7. output_proj    : O = attn @ Wo  (GEMM)
  8. residual_1
  9. layernorm-2
 10. mlp_linear1    : up-projection to 4*d_model
 11. mlp_gelu       : non-linearity on activation unit
 12. mlp_linear2    : down-projection to d_model
 13. residual_2
 14. output_logits  : final unembedding GEMM (d_model × vocab)
 15. argmax         : pick next token
 16. detokenize     : show predicted token

The math is faithful (numpy reference); cycle counts are reduced for
visualization tractability.
"""

from __future__ import annotations
import math
from typing import Any, Optional
import numpy as np

from .llm_common import make_cycle, dma_cycles, tile_gemm_schedule
from .attention import generate_attention_schedule


# ─────────────────────────────────────────────────────────────────────────────
# Tokenizer (tiny char-level / hashed BPE-like)
# ─────────────────────────────────────────────────────────────────────────────

def tokenize(text: str, vocab_size: int) -> list[int]:
    """Deterministic char→ID hashing (vocab_size buckets)."""
    ids = []
    for ch in text:
        ids.append((ord(ch) * 1103515245 + 12345) % vocab_size)
    if not ids:
        ids = [1]
    return ids


def detokenize(token_id: int, vocab_size: int) -> str:
    """Reverse mapping: best-effort printable preview."""
    # Not bijective; pick a representative printable char per bucket.
    return chr(33 + (token_id % 94))


# ─────────────────────────────────────────────────────────────────────────────
# Tokenize-stage schedule
# ─────────────────────────────────────────────────────────────────────────────

def _sched_tokenize(text: str, token_ids: list[int], token_idx: int,
                    kv_cache_size: int, layer_idx: int) -> list[dict]:
    return [
        make_cycle(
            phase="load",
            description=f"[Tokenize] '{text[:24]}' → {len(token_ids)} token IDs",
            llm_stage="tokenize",
            layer_idx=layer_idx,
            token_idx=token_idx,
            kv_cache_size=kv_cache_size,
            llm_meta={
                "input_text": text,
                "token_ids": token_ids,
                "n_tokens": len(token_ids),
            },
            action_type="dma_load",
        ),
        make_cycle(
            phase="load",
            description=f"[Tokenize] Control-unit dispatches {len(token_ids)} tokens to embedding lookup",
            llm_stage="tokenize",
            layer_idx=layer_idx,
            token_idx=token_idx,
            kv_cache_size=kv_cache_size,
            llm_meta={"token_ids": token_ids},
            action_type="dma_load",
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Embedding lookup (DRAM → SRAM gather)
# ─────────────────────────────────────────────────────────────────────────────

def _sched_embed(token_id: int, d_model: int, embedding: np.ndarray,
                 token_idx: int, kv_cache_size: int) -> list[dict]:
    row = embedding[token_id]
    bytes_ = d_model * 4
    cycles = dma_cycles(
        label=f"embed[token_id={token_id}] → vec({d_model})",
        bytes_=bytes_,
        buffer_name="embedding_row",
        llm_stage="embed",
        token_idx=token_idx,
        kv_cache_size=kv_cache_size,
        fixed_cycles=3,
        min_cycles=3,
        llm_meta={
            "token_id": int(token_id),
            "d_model": int(d_model),
            "embedding_vector": [round(float(v), 4) for v in row[:16]],
            "vocab_size_shown": int(embedding.shape[0]),
        },
    )
    return cycles


# ─────────────────────────────────────────────────────────────────────────────
# LayerNorm (special-function unit, sequential)
# ─────────────────────────────────────────────────────────────────────────────

def _sched_layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
                     *, layer_idx: int, token_idx: int, kv_cache_size: int,
                     tag: str) -> tuple[list[dict], np.ndarray]:
    mu = float(x.mean())
    var = float(x.var())
    eps = 1e-5
    inv = 1.0 / math.sqrt(var + eps)
    normed = (x - mu) * inv
    out = normed * gamma + beta

    common = dict(
        llm_stage="layernorm",
        layer_idx=layer_idx,
        token_idx=token_idx,
        kv_cache_size=kv_cache_size,
    )
    base_meta = {
        "tag": tag,
        "d_model": int(x.shape[-1]),
        "x_preview": [round(float(v), 4) for v in x.flatten()[:8]],
        "gamma_preview": [round(float(v), 4) for v in gamma[:8]],
        "beta_preview": [round(float(v), 4) for v in beta[:8]],
    }
    cycles = [
        make_cycle(
            phase="compute",
            description=f"[LayerNorm-{tag}] step 1: compute mean μ over d={x.shape[-1]}",
            llm_meta={**base_meta, "substep": "mean", "mean": round(mu, 6)},
            action_type="mac",
            **common,
        ),
        make_cycle(
            phase="compute",
            description=f"[LayerNorm-{tag}] step 2: compute variance σ²",
            llm_meta={**base_meta, "substep": "var", "mean": round(mu, 6),
                      "var": round(var, 6)},
            action_type="mac",
            **common,
        ),
        make_cycle(
            phase="compute",
            description=f"[LayerNorm-{tag}] step 3: normalize x̂ = (x − μ)/√(σ² + ε)",
            llm_meta={**base_meta, "substep": "normalize",
                      "mean": round(mu, 6), "var": round(var, 6),
                      "inv_std": round(inv, 6),
                      "normed_preview": [round(float(v), 4) for v in normed.flatten()[:8]]},
            action_type="mac",
            **common,
        ),
        make_cycle(
            phase="compute",
            description=f"[LayerNorm-{tag}] step 4: scale & shift y = γ·x̂ + β",
            llm_meta={**base_meta, "substep": "affine",
                      "out_preview": [round(float(v), 4) for v in out.flatten()[:8]]},
            action_type="mac",
            **common,
        ),
    ]
    return cycles, out


# ─────────────────────────────────────────────────────────────────────────────
# Linear projection (GEMM via tile_gemm_schedule)
# ─────────────────────────────────────────────────────────────────────────────

def _sched_linear(x: np.ndarray, W: np.ndarray, *,
                  llm_stage: str, label: str,
                  layer_idx: int, token_idx: int, kv_cache_size: int,
                  head_idx: Optional[int] = None,
                  grid_size: int = 8) -> tuple[list[dict], np.ndarray]:
    """
    x:  (1, d_in)
    W:  (d_in, d_out)
    out: (1, d_out)
    """
    out = x @ W
    cycles = tile_gemm_schedule(
        x, W,
        llm_stage=llm_stage,
        label=label,
        layer_idx=layer_idx,
        token_idx=token_idx,
        head_idx=head_idx,
        kv_cache_size=kv_cache_size,
        grid_size=grid_size,
        llm_meta_extra={
            "input_preview": [round(float(v), 4) for v in x.flatten()[:8]],
            "weight_shape": list(W.shape),
            "output_preview": [round(float(v), 4) for v in out.flatten()[:8]],
        },
    )
    return cycles, out


# ─────────────────────────────────────────────────────────────────────────────
# KV-cache append (SRAM write)
# ─────────────────────────────────────────────────────────────────────────────

def _sched_kv_append(k_vec: np.ndarray, v_vec: np.ndarray,
                     kv_cache_size_after: int, *,
                     layer_idx: int, token_idx: int, d_model: int) -> list[dict]:
    bytes_ = (k_vec.size + v_vec.size) * 4
    return [
        make_cycle(
            phase="store",
            description=f"[KV-cache] Append token #{token_idx}: write K,V vectors to SRAM cache region (size now {kv_cache_size_after})",
            llm_stage="kv_append",
            layer_idx=layer_idx,
            token_idx=token_idx,
            kv_cache_size=kv_cache_size_after,
            llm_meta={
                "k_preview": [round(float(v), 4) for v in k_vec.flatten()[:8]],
                "v_preview": [round(float(v), 4) for v in v_vec.flatten()[:8]],
                "bytes_written": int(bytes_),
                "cache_size_after": int(kv_cache_size_after),
                "d_model": int(d_model),
            },
            action_type="writeback",
        )
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Multi-head attention over cached K,V
# ─────────────────────────────────────────────────────────────────────────────

def _sched_mha(q_vec: np.ndarray,        # (d_model,)
               K_cache: np.ndarray,       # (T, d_model)
               V_cache: np.ndarray,       # (T, d_model)
               n_heads: int, d_head: int,
               *, layer_idx: int, token_idx: int,
               kv_cache_size: int) -> tuple[list[dict], np.ndarray]:
    """
    Compute attention for the *current* query against all cached K,V.
    Output: (d_model,) — concat of per-head outputs.
    """
    T = K_cache.shape[0]
    cycles: list[dict] = []
    out = np.zeros(n_heads * d_head, dtype=np.float32)
    scale = 1.0 / math.sqrt(d_head)

    for h in range(n_heads):
        s, e = h * d_head, (h + 1) * d_head
        q_h = q_vec[s:e]                  # (d_head,)
        K_h = K_cache[:, s:e]             # (T, d_head)
        V_h = V_cache[:, s:e]             # (T, d_head)

        # QK^T: dot(q_h, K_h[t]) for t in 0..T-1  → vector (T,)
        scores = K_h @ q_h * scale         # (T,)
        # softmax
        m = float(scores.max())
        exps = np.exp(scores - m)
        sum_exp = float(exps.sum())
        weights = exps / sum_exp          # (T,)
        # weighted sum: weights @ V_h → (d_head,)
        ctx = weights @ V_h
        out[s:e] = ctx

        common = dict(
            llm_stage="attention",
            layer_idx=layer_idx,
            token_idx=token_idx,
            head_idx=h,
            kv_cache_size=kv_cache_size,
        )
        meta_base = {
            "n_heads": int(n_heads),
            "d_head": int(d_head),
            "T_cached": int(T),
            "head_idx": int(h),
        }

        # Cycle 1: QK^T  (1 cycle, all T PEs in row 0 fire — visualize on PE grid)
        pe_instr: dict[tuple, dict] = {}
        for t in range(min(T, 8)):
            for k in range(min(d_head, 8)):
                pe_instr.setdefault((t, k), {
                    "instruction": "MAC",
                    "reg_a": round(float(q_h[k % d_head]), 6),
                    "reg_b": round(float(K_h[t, k % d_head]), 6),
                })
        cycles.append(make_cycle(
            phase="compute",
            description=f"[Attention h={h}] QK^T: dot(q, K[t]) for all cached t ({T} tokens)",
            llm_meta={**meta_base, "substep": "qkt",
                      "q_preview": [round(float(v), 4) for v in q_h[:8]],
                      "scores": [round(float(v), 4) for v in scores[:8]]},
            pe_instructions=pe_instr, action_type="mac", **common,
        ))

        # Cycle 2: softmax (special unit)
        cycles.append(make_cycle(
            phase="compute",
            description=f"[Attention h={h}] Softmax on dedicated unit ({T} scores)",
            llm_meta={**meta_base, "substep": "softmax",
                      "max": round(m, 6), "sum_exp": round(sum_exp, 6),
                      "weights": [round(float(v), 4) for v in weights[:8]]},
            action_type="mac", **common,
        ))

        # Cycle 3: weighted sum V
        pe_instr2: dict[tuple, dict] = {}
        for k in range(min(d_head, 8)):
            for t in range(min(T, 8)):
                pe_instr2.setdefault((k, t), {
                    "instruction": "MAC",
                    "reg_a": round(float(weights[t]), 6),
                    "reg_b": round(float(V_h[t, k % d_head]), 6),
                })
        cycles.append(make_cycle(
            phase="compute",
            description=f"[Attention h={h}] Weighted sum: ctx = softmax × V ({T} tokens)",
            llm_meta={**meta_base, "substep": "weighted_sum",
                      "ctx_preview": [round(float(v), 4) for v in ctx[:8]]},
            pe_instructions=pe_instr2, action_type="mac", **common,
        ))

    return cycles, out


# ─────────────────────────────────────────────────────────────────────────────
# GELU on dedicated activation unit
# ─────────────────────────────────────────────────────────────────────────────

def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _sched_gelu(x: np.ndarray, *, layer_idx: int, token_idx: int,
                kv_cache_size: int) -> tuple[list[dict], np.ndarray]:
    out = _gelu(x)
    cycles = [
        make_cycle(
            phase="compute",
            description=f"[GELU] Activation unit applies GELU element-wise to {x.size} values (pipelined)",
            llm_stage="mlp_gelu",
            layer_idx=layer_idx,
            token_idx=token_idx,
            kv_cache_size=kv_cache_size,
            llm_meta={
                "d_in": int(x.size),
                "input_preview": [round(float(v), 4) for v in x.flatten()[:8]],
                "output_preview": [round(float(v), 4) for v in out.flatten()[:8]],
            },
            action_type="mac",
        ),
        make_cycle(
            phase="compute",
            description=f"[GELU] Pipeline drain ({x.size} elements processed)",
            llm_stage="mlp_gelu",
            layer_idx=layer_idx,
            token_idx=token_idx,
            kv_cache_size=kv_cache_size,
            llm_meta={"d_in": int(x.size)},
            action_type="mac",
        ),
    ]
    return cycles, out


# ─────────────────────────────────────────────────────────────────────────────
# Residual add (element-wise on PEs)
# ─────────────────────────────────────────────────────────────────────────────

def _sched_residual(a: np.ndarray, b: np.ndarray, tag: str,
                    *, layer_idx: int, token_idx: int,
                    kv_cache_size: int) -> tuple[list[dict], np.ndarray]:
    out = a + b
    return [
        make_cycle(
            phase="compute",
            description=f"[Residual-{tag}] y = a + b   (element-wise on PE row 0)",
            llm_stage="residual",
            layer_idx=layer_idx,
            token_idx=token_idx,
            kv_cache_size=kv_cache_size,
            llm_meta={
                "tag": tag,
                "a_preview": [round(float(v), 4) for v in a.flatten()[:8]],
                "b_preview": [round(float(v), 4) for v in b.flatten()[:8]],
                "out_preview": [round(float(v), 4) for v in out.flatten()[:8]],
            },
            action_type="mac",
        )
    ], out


# ─────────────────────────────────────────────────────────────────────────────
# Argmax (control unit)
# ─────────────────────────────────────────────────────────────────────────────

def _sched_argmax(logits: np.ndarray, *, layer_idx: int, token_idx: int,
                  kv_cache_size: int) -> tuple[list[dict], int]:
    next_id = int(np.argmax(logits))
    top5_idx = list(np.argsort(-logits)[:5])
    cycles = [
        make_cycle(
            phase="compute",
            description=f"[Argmax] Scan {logits.size} logits → next_token={next_id}",
            llm_stage="argmax",
            layer_idx=layer_idx,
            token_idx=token_idx,
            kv_cache_size=kv_cache_size,
            llm_meta={
                "next_token": int(next_id),
                "top5": [int(i) for i in top5_idx],
                "top5_logits": [round(float(logits[i]), 4) for i in top5_idx],
                "vocab_size": int(logits.size),
            },
            action_type="mac",
        )
    ]
    return cycles, next_id


# ─────────────────────────────────────────────────────────────────────────────
# Top-level pipeline
# ─────────────────────────────────────────────────────────────────────────────

def generate_llm_schedule(
    text: str,
    *,
    max_new_tokens: int = 4,
    d_model: int = 64,
    n_heads: int = 4,
    mlp_hidden: int = 256,
    vocab_size: int = 256,
    layer_idx: int = 0,
    grid_size: int = 8,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """
    Returns (schedule, summary).
    """
    assert d_model % n_heads == 0
    d_head = d_model // n_heads
    rng = np.random.default_rng(seed)

    # Random weights for ONE transformer layer + embedding/unembedding.
    Wemb = rng.normal(0, 0.05, (vocab_size, d_model)).astype(np.float32)
    g1   = np.ones(d_model, dtype=np.float32)
    b1   = np.zeros(d_model, dtype=np.float32)
    Wq   = rng.normal(0, 0.05, (d_model, d_model)).astype(np.float32)
    Wk   = rng.normal(0, 0.05, (d_model, d_model)).astype(np.float32)
    Wv   = rng.normal(0, 0.05, (d_model, d_model)).astype(np.float32)
    Wo   = rng.normal(0, 0.05, (d_model, d_model)).astype(np.float32)
    g2   = np.ones(d_model, dtype=np.float32)
    b2   = np.zeros(d_model, dtype=np.float32)
    W1   = rng.normal(0, 0.05, (d_model, mlp_hidden)).astype(np.float32)
    W2   = rng.normal(0, 0.05, (mlp_hidden, d_model)).astype(np.float32)
    Wlm  = rng.normal(0, 0.05, (d_model, vocab_size)).astype(np.float32)

    schedule: list[dict] = []
    stage_counts: dict[str, int] = {}

    def push(cycles: list[dict]) -> None:
        for c in cycles:
            stage = c.get("llm_stage", "?")
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
        schedule.extend(cycles)

    # ── Prompt tokenize (only once at start) ─────────────────────────────
    prompt_ids = tokenize(text, vocab_size)
    push(_sched_tokenize(text, prompt_ids, token_idx=0, kv_cache_size=0,
                         layer_idx=layer_idx))

    # KV cache (T, d_model)
    K_cache = np.zeros((0, d_model), dtype=np.float32)
    V_cache = np.zeros((0, d_model), dtype=np.float32)

    # We'll feed prompt tokens one by one (prefill) then continue with
    # generated tokens.  For visualization we keep prompt short (first 2 chars).
    prompt_to_feed = prompt_ids[:2]
    generated_ids: list[int] = []

    def run_one_token(input_id: int, token_idx: int, is_generated: bool):
        nonlocal K_cache, V_cache
        kv_T = K_cache.shape[0]

        # 1. Embed
        push(_sched_embed(input_id, d_model, Wemb,
                          token_idx=token_idx, kv_cache_size=kv_T))
        x = Wemb[input_id].copy()                       # (d_model,)

        residual = x.copy()
        # 2. LayerNorm-1
        ln1_cycles, x = _sched_layernorm(
            x, g1, b1,
            layer_idx=layer_idx, token_idx=token_idx,
            kv_cache_size=kv_T, tag="pre-attn",
        )
        push(ln1_cycles)

        # 3. Q,K,V projections  (1,d_model) × (d_model,d_model)
        x_1d = x.reshape(1, d_model)
        q_cycles, q = _sched_linear(x_1d, Wq, llm_stage="qkv_proj",
                                    label="Q_proj", layer_idx=layer_idx,
                                    token_idx=token_idx, kv_cache_size=kv_T,
                                    grid_size=grid_size)
        push(q_cycles)
        k_cycles, k = _sched_linear(x_1d, Wk, llm_stage="qkv_proj",
                                    label="K_proj", layer_idx=layer_idx,
                                    token_idx=token_idx, kv_cache_size=kv_T,
                                    grid_size=grid_size)
        push(k_cycles)
        v_cycles, v = _sched_linear(x_1d, Wv, llm_stage="qkv_proj",
                                    label="V_proj", layer_idx=layer_idx,
                                    token_idx=token_idx, kv_cache_size=kv_T,
                                    grid_size=grid_size)
        push(v_cycles)

        q_vec = q.flatten()
        k_vec = k.flatten()
        v_vec = v.flatten()

        # 4. Append to KV cache
        K_cache = np.vstack([K_cache, k_vec[None, :]])
        V_cache = np.vstack([V_cache, v_vec[None, :]])
        push(_sched_kv_append(k_vec, v_vec,
                              kv_cache_size_after=K_cache.shape[0],
                              layer_idx=layer_idx, token_idx=token_idx,
                              d_model=d_model))

        # 5. Multi-head attention
        attn_cycles, attn_out = _sched_mha(
            q_vec, K_cache, V_cache,
            n_heads=n_heads, d_head=d_head,
            layer_idx=layer_idx, token_idx=token_idx,
            kv_cache_size=K_cache.shape[0],
        )
        push(attn_cycles)

        # 6. Output projection
        o_cycles, o = _sched_linear(
            attn_out.reshape(1, d_model), Wo,
            llm_stage="output_proj", label="O_proj",
            layer_idx=layer_idx, token_idx=token_idx,
            kv_cache_size=K_cache.shape[0], grid_size=grid_size,
        )
        push(o_cycles)
        o_vec = o.flatten()

        # 7. Residual 1
        res1_cycles, x = _sched_residual(residual, o_vec, "post-attn",
                                         layer_idx=layer_idx,
                                         token_idx=token_idx,
                                         kv_cache_size=K_cache.shape[0])
        push(res1_cycles)

        # 8. LayerNorm-2
        residual2 = x.copy()
        ln2_cycles, x = _sched_layernorm(
            x, g2, b2,
            layer_idx=layer_idx, token_idx=token_idx,
            kv_cache_size=K_cache.shape[0], tag="pre-mlp",
        )
        push(ln2_cycles)

        # 9. MLP linear-1
        m1_cycles, m1 = _sched_linear(
            x.reshape(1, d_model), W1,
            llm_stage="mlp_linear1", label="MLP-Up",
            layer_idx=layer_idx, token_idx=token_idx,
            kv_cache_size=K_cache.shape[0], grid_size=grid_size,
        )
        push(m1_cycles)

        # 10. GELU
        g_cycles, m1g = _sched_gelu(m1.flatten(), layer_idx=layer_idx,
                                    token_idx=token_idx,
                                    kv_cache_size=K_cache.shape[0])
        push(g_cycles)

        # 11. MLP linear-2
        m2_cycles, m2 = _sched_linear(
            m1g.reshape(1, mlp_hidden), W2,
            llm_stage="mlp_linear2", label="MLP-Down",
            layer_idx=layer_idx, token_idx=token_idx,
            kv_cache_size=K_cache.shape[0], grid_size=grid_size,
        )
        push(m2_cycles)
        m2_vec = m2.flatten()

        # 12. Residual 2
        res2_cycles, x_final = _sched_residual(residual2, m2_vec, "post-mlp",
                                               layer_idx=layer_idx,
                                               token_idx=token_idx,
                                               kv_cache_size=K_cache.shape[0])
        push(res2_cycles)

        return x_final

    # ── PREFILL prompt tokens ────────────────────────────────────────────
    last_hidden = None
    for ti, tid in enumerate(prompt_to_feed):
        last_hidden = run_one_token(tid, token_idx=ti, is_generated=False)

    # ── GENERATE new tokens ──────────────────────────────────────────────
    cur_id = prompt_to_feed[-1]
    for g in range(max_new_tokens):
        ti = len(prompt_to_feed) + g

        # Output logits + argmax for *previous* hidden state, then feed new id
        logits_cycles, logits = _sched_linear(
            last_hidden.reshape(1, d_model), Wlm,
            llm_stage="output_logits", label="LM-Head",
            layer_idx=layer_idx, token_idx=ti, kv_cache_size=K_cache.shape[0],
            grid_size=grid_size,
        )
        push(logits_cycles)

        am_cycles, next_id = _sched_argmax(
            logits.flatten(), layer_idx=layer_idx, token_idx=ti,
            kv_cache_size=K_cache.shape[0],
        )
        push(am_cycles)

        # Detokenize
        push([make_cycle(
            phase="store",
            description=f"[Detokenize] token_id={next_id} → '{detokenize(next_id, vocab_size)}'",
            llm_stage="detokenize",
            layer_idx=layer_idx, token_idx=ti,
            kv_cache_size=K_cache.shape[0],
            llm_meta={
                "next_token_id": int(next_id),
                "next_token_str": detokenize(next_id, vocab_size),
                "generated_so_far": [int(x) for x in generated_ids + [next_id]],
            },
            action_type="dma_store",
        )])
        generated_ids.append(next_id)

        # Now run the new token through the layer (autoregressive step)
        last_hidden = run_one_token(next_id, token_idx=ti + 1, is_generated=True)
        cur_id = next_id

    summary = {
        "config": {
            "d_model": d_model,
            "n_heads": n_heads,
            "d_head": d_head,
            "mlp_hidden": mlp_hidden,
            "vocab_size": vocab_size,
            "max_new_tokens": max_new_tokens,
            "grid_size": grid_size,
        },
        "prompt_text": text,
        "prompt_token_ids": prompt_ids,
        "prompt_fed_ids": [int(x) for x in prompt_to_feed],
        "generated_ids": [int(x) for x in generated_ids],
        "generated_text": "".join(detokenize(i, vocab_size) for i in generated_ids),
        "stage_counts": stage_counts,
        "total_cycles": len(schedule),
    }

    return schedule, summary
