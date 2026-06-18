import React from 'react'
import type { CycleSnapshot } from '../types/simulation'

interface Props {
  snapshot: CycleSnapshot | null
}

const STEP_COLORS = [
  { bg: '#FEF3C7', activeBg: '#FCD34D', border: '#F59E0B', text: '#92400E', label: 'Find Max',        detail: 'max' },
  { bg: '#DBEAFE', activeBg: '#93C5FD', border: '#3B82F6', text: '#1E40AF', label: 'Subtract & Exp',   detail: 'e^(x-max)' },
  { bg: '#FEE2E2', activeBg: '#FCA5A5', border: '#EF4444', text: '#991B1B', label: 'Sum Reduction',    detail: 'Σ' },
  { bg: '#ECFDF5', activeBg: '#6EE7B7', border: '#10B981', text: '#065F46', label: 'Normalize',        detail: '÷ sum' },
]

// How many rows total the attention has (we use 4 as default from backend)
const TOTAL_ROWS = 4

export default function SoftmaxUnitVisualization({ snapshot }: Props) {
  if (!snapshot || snapshot.attention_phase !== 'softmax') {
    return null
  }

  const softmaxRow = snapshot.softmax_row ?? 0
  const softmaxSubstep = snapshot.softmax_substep ?? 0
  const inputValues = snapshot.softmax_input_values ?? []
  const maxValue = snapshot.softmax_max_value ?? 0
  const minusMaxValues = snapshot.softmax_minus_max ?? []
  const expValues = snapshot.softmax_exp_values ?? []
  const sumValue = snapshot.softmax_sum_value ?? 0
  const normalizedValues = snapshot.softmax_normalized ?? []

  const stepIdx = softmaxSubstep - 1  // 0-based
  const stepColor = STEP_COLORS[stepIdx] ?? STEP_COLORS[0]
  
  // Get active cells from backend or calculate them
  const currentCycle = snapshot.softmax_cycle ?? (softmaxRow + softmaxSubstep)
  const activeRowsInCycle = snapshot.softmax_active_cells ?? (() => {
    const cells: Array<{row: number, step: number}> = []
    for (let row = 0; row < TOTAL_ROWS; row++) {
      for (let step = 1; step <= 4; step++) {
        if (row + step === currentCycle) {
          cells.push({row, step})
        }
      }
    }
    return cells
  })()

  return (
    <div style={{
      padding: '14px',
      background: 'linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%)',
      border: `3px solid ${stepColor.border}`,
      borderRadius: '12px',
      marginBottom: '16px',
      boxShadow: `0 4px 15px ${stepColor.border}33`,
    }}>
      {/* Compact Header */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        gap: '8px',
        marginBottom: '12px',
        flexWrap: 'wrap',
      }}>
        <span style={{ fontSize: '18px' }}>⚙️</span>
        <span style={{
          fontSize: '12px',
          fontWeight: 800,
          color: '#92400E',
          fontFamily: 'monospace',
          letterSpacing: '0.05em',
        }}>
          DEDICATED SOFTMAX UNIT — Pipeline Cycle {currentCycle}/7
        </span>
        <span style={{
          marginLeft: 'auto',
          padding: '4px 10px',
          background: '#1E293B',
          border: '1px solid #475569',
          borderRadius: '8px',
          fontSize: '8px',
          fontWeight: 700,
          color: '#F1F5F9',
          fontFamily: 'monospace',
          display: 'flex',
          gap: '6px',
          flexWrap: 'wrap',
        }}>
          {activeRowsInCycle.map((item, idx) => (
            <span key={idx} style={{
              padding: '2px 6px',
              background: STEP_COLORS[item.step - 1].activeBg,
              border: `1px solid ${STEP_COLORS[item.step - 1].border}`,
              borderRadius: '4px',
              color: STEP_COLORS[item.step - 1].text,
              fontWeight: 700,
            }}>
              Row{item.row}-S{item.step}
            </span>
          ))}
        </span>
      </div>

      {/* 3-Column Layout: SRAM Input | Softmax Unit | SRAM Output */}
      <div style={{ display: 'flex', gap: '10px', alignItems: 'stretch' }}>

        {/* ── LEFT: SRAM Input ── */}
        <div style={{
          flex: '0 0 110px',
          padding: '10px',
          background: 'linear-gradient(135deg, #F0FDF4 0%, #D1FAE5 100%)',
          border: '2px solid #10B981',
          borderRadius: '8px',
          boxShadow: '0 2px 8px #10B98120',
        }}>
          <div style={{ fontWeight: 700, color: '#065F46', fontSize: '9px', marginBottom: '2px' }}>📦 SRAM Buffer</div>
          <div style={{ fontSize: '8px', color: '#047857', marginBottom: '8px' }}>Input Scores</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
            {Array.from({ length: TOTAL_ROWS }, (_, rowIdx) => (
              <div
                key={rowIdx}
                style={{
                  padding: '3px 6px',
                  background: rowIdx === softmaxRow ? stepColor.activeBg : '#FFFFFF',
                  border: rowIdx === softmaxRow ? `2px solid ${stepColor.border}` : '1px solid #D1FAE5',
                  borderRadius: '4px',
                  fontSize: '8px',
                  fontFamily: 'monospace',
                  fontWeight: rowIdx === softmaxRow ? 700 : 500,
                  color: rowIdx === softmaxRow ? stepColor.text : '#6B7280',
                  textAlign: 'center',
                  boxShadow: rowIdx === softmaxRow ? `0 0 6px ${stepColor.border}60` : 'none',
                }}
              >
                {rowIdx === softmaxRow && inputValues.length > 0
                  ? `row ${rowIdx} ← active`
                  : `row ${rowIdx}`
                }
              </div>
            ))}
          </div>
        </div>

        {/* ── CENTER: Softmax Unit Steps ── */}
        <div style={{
          flex: 1,
          padding: '10px',
          background: '#FFFBEB',
          border: `2px solid ${stepColor.border}`,
          borderRadius: '8px',
          boxShadow: `0 4px 12px ${stepColor.border}25`,
        }}>
          <div style={{ fontSize: '8px', fontWeight: 700, color: '#92400E', marginBottom: '8px', textAlign: 'center' }}>
            ⚡ 4-STEP PIPELINE
          </div>

          {/* Step chips horizontal */}
          <div style={{ display: 'flex', gap: '4px', marginBottom: '10px' }}>
            {STEP_COLORS.map((s, i) => {
              const sNum = i + 1
              const isActive = sNum === softmaxSubstep
              return (
                <div
                  key={sNum}
                  style={{
                    flex: 1,
                    padding: '5px 4px',
                    background: isActive ? s.activeBg : s.bg,
                    border: isActive ? `2px solid ${s.border}` : `1px solid ${s.border}80`,
                    borderRadius: '6px',
                    textAlign: 'center',
                    boxShadow: isActive ? `0 2px 8px ${s.border}50` : 'none',
                    transition: 'all 0.2s',
                  }}
                >
                  <div style={{ fontSize: '9px', fontWeight: 800, color: isActive ? s.text : '#94A3B8' }}>
                    {sNum}
                  </div>
                  <div style={{ fontSize: '7px', fontWeight: isActive ? 700 : 400, color: isActive ? s.text : '#94A3B8', lineHeight: 1.2 }}>
                    {s.label}
                  </div>
                </div>
              )
            })}
          </div>

          {/* Active step data */}
          <div style={{
            padding: '8px',
            background: stepColor.bg,
            border: `1px solid ${stepColor.border}`,
            borderRadius: '6px',
            fontSize: '8px',
            fontFamily: 'monospace',
            color: stepColor.text,
          }}>
            {softmaxSubstep === 1 && (
              <>
                <div style={{ fontWeight: 700, marginBottom: '4px' }}>Scanning scores in Row {softmaxRow}:</div>
                <div style={{ display: 'flex', gap: '3px', flexWrap: 'wrap' }}>
                  {inputValues.map((v: number, i: number) => (
                    <span key={i} style={{
                      padding: '2px 5px',
                      background: v === maxValue ? stepColor.activeBg : '#FFFFFF',
                      border: `1px solid ${stepColor.border}`,
                      borderRadius: '3px',
                      fontWeight: v === maxValue ? 700 : 400,
                    }}>{v.toFixed(3)}</span>
                  ))}
                </div>
                <div style={{ marginTop: '5px', fontWeight: 700 }}>→ max = {maxValue.toFixed(3)}</div>
              </>
            )}
            {softmaxSubstep === 2 && (
              <>
                <div style={{ fontWeight: 700, marginBottom: '4px' }}>Subtract max ({maxValue.toFixed(3)}) → exp:</div>
                <div style={{ display: 'flex', gap: '3px', flexWrap: 'wrap' }}>
                  {minusMaxValues.map((v: number, i: number) => (
                    <span key={i} style={{ padding: '2px 5px', background: '#FFFFFF', border: `1px solid ${stepColor.border}`, borderRadius: '3px' }}>
                      {v.toFixed(3)}
                    </span>
                  ))}
                </div>
                <div style={{ marginTop: '4px', fontWeight: 700 }}>exp values:</div>
                <div style={{ display: 'flex', gap: '3px', flexWrap: 'wrap', marginTop: '3px' }}>
                  {expValues.map((v: number, i: number) => (
                    <span key={i} style={{ padding: '2px 5px', background: stepColor.activeBg, border: `1px solid ${stepColor.border}`, borderRadius: '3px', fontWeight: 600 }}>
                      {v.toFixed(3)}
                    </span>
                  ))}
                </div>
              </>
            )}
            {softmaxSubstep === 3 && (
              <>
                <div style={{ fontWeight: 700, marginBottom: '4px' }}>Summing all exp values:</div>
                <div style={{ display: 'flex', gap: '3px', flexWrap: 'wrap' }}>
                  {expValues.map((v: number, i: number) => (
                    <span key={i} style={{ padding: '2px 5px', background: '#FFFFFF', border: `1px solid ${stepColor.border}`, borderRadius: '3px' }}>
                      {v.toFixed(3)}
                    </span>
                  ))}
                </div>
                <div style={{ marginTop: '5px', fontWeight: 700 }}>→ Σ = {sumValue.toFixed(3)}</div>
              </>
            )}
            {softmaxSubstep === 4 && (
              <>
                <div style={{ fontWeight: 700, marginBottom: '4px' }}>Dividing each by Σ ({sumValue.toFixed(3)}):</div>
                <div style={{ display: 'flex', gap: '3px', flexWrap: 'wrap' }}>
                  {normalizedValues.map((v: number, i: number) => (
                    <span key={i} style={{ padding: '2px 5px', background: stepColor.activeBg, border: `2px solid ${stepColor.border}`, borderRadius: '3px', fontWeight: 700 }}>
                      {v.toFixed(3)}
                    </span>
                  ))}
                </div>
                <div style={{ marginTop: '5px', fontWeight: 700 }}>
                  ✓ Sum = {normalizedValues.reduce((a: number, b: number) => a + b, 0).toFixed(3)}
                </div>
              </>
            )}
          </div>

          {/* PE Idle warning */}
          <div style={{
            marginTop: '8px',
            padding: '5px 8px',
            background: '#FEE2E2',
            border: '1px solid #F87171',
            borderRadius: '5px',
            fontSize: '8px',
            color: '#991B1B',
            fontWeight: 700,
            textAlign: 'center',
          }}>
            ⚠️ PE Array: IDLE
          </div>
        </div>

        {/* ── RIGHT: SRAM Output ── */}
        <div style={{
          flex: '0 0 110px',
          padding: '10px',
          background: 'linear-gradient(135deg, #F0FDF4 0%, #D1FAE5 100%)',
          border: '2px solid #10B981',
          borderRadius: '8px',
          boxShadow: '0 2px 8px #10B98120',
        }}>
          <div style={{ fontWeight: 700, color: '#065F46', fontSize: '9px', marginBottom: '2px' }}>📦 SRAM Buffer</div>
          <div style={{ fontSize: '8px', color: '#047857', marginBottom: '8px' }}>Attn Weights</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
            {Array.from({ length: TOTAL_ROWS }, (_, rowIdx) => (
              <div
                key={rowIdx}
                style={{
                  padding: '3px 6px',
                  background: rowIdx === softmaxRow && softmaxSubstep === 4 ? STEP_COLORS[3].activeBg : '#FFFFFF',
                  border: rowIdx === softmaxRow && softmaxSubstep === 4 ? `2px solid #10B981` : '1px solid #D1FAE5',
                  borderRadius: '4px',
                  fontSize: '7px',
                  fontFamily: 'monospace',
                  fontWeight: rowIdx === softmaxRow && softmaxSubstep === 4 ? 700 : 500,
                  color: rowIdx === softmaxRow && softmaxSubstep === 4 ? '#065F46' : '#6B7280',
                  textAlign: 'center',
                }}
              >
                {rowIdx === softmaxRow && softmaxSubstep === 4 && normalizedValues.length > 0
                  ? normalizedValues.map((v: number) => v.toFixed(2)).join(' ')
                  : `row ${rowIdx}`
                }
              </div>
            ))}
          </div>
        </div>

      </div>
    </div>
  )
}
