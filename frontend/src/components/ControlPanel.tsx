import React, { useState } from 'react'
import type { OpType, ViewMode } from '../store/simulationStore'

interface Props {
  op: OpType
  viewMode: ViewMode
  loading: boolean
  onOpChange: (op: OpType) => void
  onViewModeChange: (m: ViewMode) => void
  onRunMatmul: (A?: number[][], B?: number[][]) => void
  onRunConv2D: () => void
  onRunAttention: () => void
  onRunLLM: () => void
  simResult: { shape?: { M: number; K: number; N: number }; total_cycles?: number; op?: string } | null
  error: string | null
}

const OPS: { id: OpType; label: string; desc: string }[] = [
  { id: 'matmul', label: 'MatMul', desc: 'C = A × B' },
  { id: 'conv2d', label: 'Conv2D', desc: 'im2col → matmul' },
  { id: 'attention', label: 'Attention', desc: 'softmax(QKᵀ/√d)V' },
  { id: 'llm', label: 'LLM', desc: '1-layer transformer' },
]

const MODES: { id: ViewMode; label: string }[] = [
  { id: 'beginner', label: 'Beginner' },
  { id: 'intermediate', label: 'Intermediate' },
  { id: 'advanced', label: 'Advanced' },
]

const chip = (txt: string, bg: string, color: string) => (
  <span style={{ fontSize: '9px', fontFamily: 'monospace', padding: '1px 5px', borderRadius: '8px', backgroundColor: bg, color }}>{txt}</span>
)

const ControlPanel: React.FC<Props> = ({
  op, viewMode, loading, onOpChange, onViewModeChange,
  onRunMatmul, onRunConv2D, onRunAttention, onRunLLM, simResult, error,
}) => {
  const [mSize, setMSize] = useState(4)
  const [kSize, setKSize] = useState(4)
  const [nSize, setNSize] = useState(4)

  function buildRandom(rows: number, cols: number, seed: number): number[][] {
    const rng = (i: number, j: number, s: number) => {
      const x = Math.sin(s * 9301 + i * 49297 + j * 233) * 10000
      return parseFloat((((x - Math.floor(x)) * 4) - 2).toFixed(3))
    }
    return Array.from({ length: rows }, (_, i) => Array.from({ length: cols }, (_, j) => rng(i, j, seed)))
  }

  function handleRun() {
    if (op === 'matmul') {
      const A = buildRandom(mSize, kSize, 42)
      const B = buildRandom(kSize, nSize, 7)
      onRunMatmul(A, B)
    } else if (op === 'conv2d') {
      onRunConv2D()
    } else if (op === 'llm') {
      onRunLLM()
    } else {
      onRunAttention()
    }
  }

  return (
    <div style={{ background: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: '8px', padding: '12px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <div style={{ width: 8, height: 8, borderRadius: '50%', backgroundColor: '#60A5FA', flexShrink: 0 }} />
        <span style={{ fontSize: '12px', color: '#1E293B', fontFamily: 'monospace', fontWeight: 600, letterSpacing: '0.05em' }}>
          INTEL NPU VISUALIZER
        </span>
        {chip('Dataflow', '#EFF6FF', '#1D4ED8')}
        {chip('8×8 PE', '#ECFDF5', '#059669')}
      </div>

      {/* Op selector */}
      <div>
        <div style={{ fontSize: '9px', color: '#64748B', fontFamily: 'monospace', marginBottom: '6px', letterSpacing: '0.08em' }}>OPERATION</div>
        <div style={{ display: 'flex', gap: '6px' }}>
          {OPS.map(({ id, label, desc }) => (
            <button
              key={id}
              onClick={() => onOpChange(id)}
              style={{
                flex: 1,
                padding: '6px 4px',
                background: op === id ? '#1D4ED8' : '#F8FAFC',
                border: `1px solid ${op === id ? '#3B82F6' : '#E2E8F0'}`,
                borderRadius: '6px',
                cursor: 'pointer',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                gap: '2px',
              }}
            >
              <span style={{ fontSize: '11px', color: op === id ? '#FFFFFF' : '#64748B', fontFamily: 'monospace', fontWeight: 600 }}>{label}</span>
              <span style={{ fontSize: '8px', color: op === id ? '#DBEAFE' : '#94A3B8', fontFamily: 'monospace' }}>{desc}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Matrix size controls (matmul only) */}
      {op === 'matmul' && (
        <div>
          <div style={{ fontSize: '9px', color: '#64748B', fontFamily: 'monospace', marginBottom: '6px', letterSpacing: '0.08em' }}>MATRIX DIMENSIONS (≤8)</div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '6px' }}>
            {[
              { label: 'M (rows A)', val: mSize, set: setMSize },
              { label: 'K (shared)', val: kSize, set: setKSize },
              { label: 'N (cols B)', val: nSize, set: setNSize },
            ].map(({ label, val, set }) => (
              <div key={label} style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
                <label style={{ fontSize: '8px', color: '#64748B', fontFamily: 'monospace' }}>{label}</label>
                <input
                  type="number" min={1} max={8} value={val}
                  onChange={e => set(Math.min(8, Math.max(1, Number(e.target.value))))}
                  style={{ background: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: '4px', color: '#1E293B', padding: '4px 6px', fontSize: '12px', fontFamily: 'monospace', width: '100%' }}
                />
              </div>
            ))}
          </div>
          <div style={{ fontSize: '8px', color: '#475569', fontFamily: 'monospace', marginTop: '4px' }}>
            Shape: A({mSize}×{kSize}) @ B({kSize}×{nSize}) → C({mSize}×{nSize}) · Uses {mSize}×{nSize} PEs
          </div>
        </div>
      )}

      {/* Conv2D info */}
      {op === 'conv2d' && (
        <div style={{ background: '#F8FAFC', borderRadius: '6px', padding: '8px', fontSize: '10px', color: '#64748B', fontFamily: 'monospace', lineHeight: '1.6' }}>
          Input: (1, 8, 8) · Weights: (4, 1, 3, 3)<br />
          im2col → matmul on PE array<br />
          Output: (4, 6, 6)
        </div>
      )}

      {/* Attention info */}
      {op === 'attention' && (
        <div style={{ background: '#F8FAFC', borderRadius: '6px', padding: '8px', fontSize: '10px', color: '#64748B', fontFamily: 'monospace', lineHeight: '1.6' }}>
          Q, K, V: (4, 4) · seq_len=4 · d_k=4<br />
          Phase A: Q@Kᵀ  Phase B: Softmax  Phase C: scores@V
        </div>
      )}

      {/* LLM info */}
      {op === 'llm' && (
        <div style={{ background: '#F8FAFC', borderRadius: '6px', padding: '8px', fontSize: '10px', color: '#64748B', fontFamily: 'monospace', lineHeight: '1.6' }}>
          d_model=32 · n_heads=4 · d_head=8<br />
          MLP: 32→64→32 · vocab=64<br />
          Prompt: "Hi" → 2 tokens generated<br />
          Pipeline: Tokenize→Embed→LN→QKV→Attn→MLP→Output
        </div>
      )}

      {/* Run button */}
      <button
        onClick={handleRun}
        disabled={loading}
        style={{
          padding: '8px 16px',
          background: loading ? '#1E3A5F' : '#059669',
          border: 'none',
          borderRadius: '6px',
          color: loading ? '#64748B' : '#ECFDF5',
          cursor: loading ? 'not-allowed' : 'pointer',
          fontSize: '12px',
          fontFamily: 'monospace',
          fontWeight: 600,
          letterSpacing: '0.05em',
        }}
      >
        {loading ? '⟳  Simulating…' : '▶  Run Simulation'}
      </button>

      {/* Error */}
      {error && (
        <div style={{ background: '#FEF2F2', border: '1px solid #FECACA', borderRadius: '4px', padding: '6px 10px', fontSize: '10px', color: '#DC2626', fontFamily: 'monospace' }}>
          {error}
        </div>
      )}

      {/* Result summary */}
      {simResult && !loading && (
        <div style={{ background: '#ECFDF5', border: '1px solid #6EE7B7', borderRadius: '6px', padding: '8px 10px', fontSize: '10px', color: '#059669', fontFamily: 'monospace', lineHeight: '1.6' }}>
          {simResult.total_cycles} cycles simulated<br />
          {simResult.shape && `A(${simResult.shape.M}×${simResult.shape.K}) @ B(${simResult.shape.K}×${simResult.shape.N})`}
          {simResult.op === 'llm' && 'Full LLM pipeline with autoregressive decoding'}
        </div>
      )}

      {/* View mode */}
      <div>
        <div style={{ fontSize: '9px', color: '#64748B', fontFamily: 'monospace', marginBottom: '6px', letterSpacing: '0.08em' }}>DETAIL LEVEL</div>
        <div style={{ display: 'flex', gap: '4px' }}>
          {MODES.map(({ id, label }) => (
            <button
              key={id}
              onClick={() => onViewModeChange(id)}
              style={{
                flex: 1,
                padding: '5px 4px',
                background: viewMode === id ? '#1D4ED8' : '#F8FAFC',
                border: `1px solid ${viewMode === id ? '#3B82F6' : '#E2E8F0'}`,
                borderRadius: '4px',
                color: viewMode === id ? '#FFFFFF' : '#64748B',
                cursor: 'pointer',
                fontSize: '10px',
                fontFamily: 'monospace',
              }}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Stats row */}
      <div style={{ display: 'flex', gap: '8px', fontSize: '9px', color: '#475569', fontFamily: 'monospace' }}>
        <span>PE grid: 8×8 = 64 PEs</span>
        <span>·</span>
        <span>SRAM: 256 KB</span>
        <span>·</span>
        <span>BW: 32 B/cy</span>
      </div>
    </div>
  )
}

export default ControlPanel
