import React from 'react'

interface Props {
  softmaxRow: number
  softmaxSubstep: number
  totalRows?: number
  currentCycle?: number  // Add explicit cycle control
  activeCells?: Array<{row: number, step: number}>  // Active cells from backend
}

const STEP_COLORS = [
  { label: 'S1', name: 'Find Max',      border: '#F59E0B', active: '#FCD34D', done: '#FEF3C7', text: '#92400E' },
  { label: 'S2', name: 'Subtract & Exp', border: '#3B82F6', active: '#93C5FD', done: '#DBEAFE', text: '#1E40AF' },
  { label: 'S3', name: 'Sum',            border: '#EF4444', active: '#FCA5A5', done: '#FEE2E2', text: '#991B1B' },
  { label: 'S4', name: 'Normalize',      border: '#10B981', active: '#6EE7B7', done: '#D1FAE5', text: '#065F46' },
]

// pipeline cycle column (1-based) = row + step  (e.g. row0/step1 → col1, row1/step1 → col2)
function pipelineCycleOf(row: number, step: number) {
  return row + step // 1-based
}

// Get all cells that execute simultaneously in a given pipeline cycle
function getSimultaneousCells(cycle: number, totalRows: number, totalSteps: number) {
  const cells: Array<{row: number, step: number}> = []
  for (let row = 0; row < totalRows; row++) {
    for (let step = 1; step <= totalSteps; step++) {
      if (pipelineCycleOf(row, step) === cycle) {
        cells.push({row, step})
      }
    }
  }
  return cells
}

export default function SoftmaxPipelineGrid({
  softmaxRow,
  softmaxSubstep,
  totalRows = 4,
  currentCycle,
  activeCells,
}: Props) {
  const totalSteps = 4
  const totalCols = totalRows + totalSteps - 1 // 7 for 4×4
  
  // Use explicit cycle if provided, otherwise calculate from current simulation position
  const currentCol = currentCycle ?? pipelineCycleOf(softmaxRow, softmaxSubstep)
  // Use activeCells from backend if provided, otherwise calculate them
  const simultaneousCells = activeCells ?? getSimultaneousCells(currentCol, totalRows, totalSteps)

  return (
    <div style={{
      padding: '14px',
      background: '#F8FAFC',
      border: '2px solid #CBD5E1',
      borderRadius: '12px',
      marginBottom: '16px',
      boxShadow: '0 2px 10px #00000012',
    }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ fontSize: '16px' }}>⚡</span>
          <span style={{
            fontSize: '11px',
            fontWeight: 800,
            color: '#1E293B',
            fontFamily: 'monospace',
            letterSpacing: '0.05em',
          }}>
            PARALLEL EXECUTION — COLUMN-WISE OPERATIONS
          </span>
        </div>
        <span style={{
          padding: '4px 12px',
          background: '#FCD34D',
          border: '2px solid #F59E0B',
          borderRadius: '10px',
          fontSize: '10px',
          fontWeight: 800,
          color: '#92400E',
          fontFamily: 'monospace',
        }}>
          Cycle {currentCol} / {totalCols}
        </span>
      </div>

      {/* Grid */}
      <div style={{ overflowX: 'auto' }}>
        <table style={{ borderCollapse: 'separate', borderSpacing: '4px', width: '100%' }}>
          <thead>
            <tr>
              {/* Row label column */}
              <th style={{ width: '52px' }} />
              {Array.from({ length: totalCols }, (_, ci) => {
                const col = ci + 1
                const isCurrent = col === currentCol
                return (
                  <th key={col} style={{
                    padding: '6px 2px',
                    fontSize: '9px',
                    fontFamily: 'monospace',
                    fontWeight: isCurrent ? 900 : 600,
                    color: isCurrent ? '#FFFFFF' : '#94A3B8',
                    textAlign: 'center',
                    background: isCurrent ? '#F59E0B' : 'transparent',
                    borderRadius: '6px',
                    minWidth: '54px',
                    boxShadow: isCurrent ? '0 0 12px #F59E0B80' : 'none',
                  }}>
                    {isCurrent ? `▼ CYCLE ${col}` : `C${col}`}
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {Array.from({ length: totalRows }, (_, rowIdx) => (
              <tr key={rowIdx}>
                {/* Row label */}
                <td style={{
                  padding: '2px 6px',
                  fontSize: '9px',
                  fontFamily: 'monospace',
                  fontWeight: rowIdx === softmaxRow ? 800 : 500,
                  color: rowIdx === softmaxRow ? '#1E293B' : '#64748B',
                  whiteSpace: 'nowrap',
                  background: rowIdx === softmaxRow ? '#F1F5F9' : 'transparent',
                  borderRadius: '4px',
                }}>
                  {rowIdx === softmaxRow ? `▶ Row ${rowIdx}` : `  Row ${rowIdx}`}
                </td>

                {Array.from({ length: totalCols }, (_, ci) => {
                  const col = ci + 1
                  // Which step is this cell? step = col - rowIdx (1-based)
                  const step = col - rowIdx
                  const isCurrent = col === currentCol
                  const hasStep = step >= 1 && step <= totalSteps
                  const sc = hasStep ? STEP_COLORS[step - 1] : null

                  // Determine cell state based on pipeline cycle progression
                  let state: 'empty' | 'scheduled' | 'active' | 'done' | 'simultaneous' = 'empty'
                  if (hasStep) {
                    const cellCycle = pipelineCycleOf(rowIdx, step)
                    
                    // Cell is done if its cycle is in the past
                    const isDone = cellCycle < currentCol
                    
                    // Cell is part of current cycle execution
                    const isCurrentCycle = cellCycle === currentCol
                    
                    // Within current cycle, determine if this is the "active" cell (simulation focus)
                    const isActiveCell = rowIdx === softmaxRow && step === softmaxSubstep && isCurrentCycle
                    
                    // Other cells in current cycle are simultaneous
                    const isSimultaneous = isCurrentCycle && !isActiveCell
                    
                    // Future cells are scheduled
                    const isScheduled = cellCycle > currentCol

                    if (isActiveCell) state = 'active'
                    else if (isSimultaneous) state = 'simultaneous'
                    else if (isDone) state = 'done'
                    else if (isScheduled) state = 'scheduled'
                  }

                  // Cell styles per state
                  let cellBg = '#FFFFFF'
                  let cellBorder = '1px solid #E2E8F0'
                  let cellColor = '#CBD5E1'
                  let cellWeight = 400
                  let cellShadow = 'none'
                  let cellContent: React.ReactNode = null

                  if (sc) {
                    if (state === 'active') {
                      cellBg = sc.active
                      cellBorder = `2px solid ${sc.border}`
                      cellColor = sc.text
                      cellWeight = 800
                      cellShadow = `0 0 8px ${sc.border}70`
                      cellContent = (
                        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1px' }}>
                          <span style={{ fontSize: '9px', fontWeight: 800 }}>{sc.label}</span>
                          <span style={{ fontSize: '6px', fontWeight: 600, lineHeight: 1.1, textAlign: 'center' }}>{sc.name}</span>
                          <span style={{ fontSize: '8px' }}>⚡</span>
                        </div>
                      )
                    } else if (state === 'simultaneous') {
                      // This cell executes in parallel with the active cell
                      cellBg = sc.active
                      cellBorder = `2px solid ${sc.border}`
                      cellColor = sc.text
                      cellWeight = 700
                      cellShadow = `0 0 6px ${sc.border}50`
                      cellContent = (
                        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1px' }}>
                          <span style={{ fontSize: '9px', fontWeight: 800 }}>{sc.label}</span>
                          <span style={{ fontSize: '6px', fontWeight: 600, lineHeight: 1.1, textAlign: 'center' }}>{sc.name}</span>
                          <span style={{ fontSize: '8px' }}>⚡</span>
                        </div>
                      )
                    } else if (state === 'done') {
                      cellBg = sc.done
                      cellBorder = `1px solid ${sc.border}80`
                      cellColor = sc.text
                      cellWeight = 600
                      cellContent = (
                        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1px' }}>
                          <span style={{ fontSize: '8px', fontWeight: 600 }}>{sc.label}</span>
                          <span style={{ fontSize: '9px' }}>✓</span>
                        </div>
                      )
                    } else {
                      // scheduled
                      cellBg = '#F8FAFC'
                      cellBorder = `1px dashed ${sc.border}60`
                      cellColor = `${sc.text}80`
                      cellWeight = 400
                      cellContent = (
                        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1px' }}>
                          <span style={{ fontSize: '8px' }}>{sc.label}</span>
                        </div>
                      )
                    }
                  }

                  return (
                    <td
                      key={col}
                      style={{
                        padding: '3px',
                        textAlign: 'center',
                        background: isCurrent ? '#F59E0B20' : 'transparent',
                        borderRadius: '4px',
                      }}
                    >
                      <div style={{
                        minHeight: '52px',
                        minWidth: '56px',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        background: isCurrent && !hasStep ? '#FEF3C7' : cellBg,
                        border: isCurrent && !hasStep ? '2px solid #F59E0B' : isCurrent && hasStep ? `3px solid ${sc?.border}` : cellBorder,
                        borderRadius: '8px',
                        fontFamily: 'monospace',
                        color: cellColor,
                        fontWeight: isCurrent && hasStep ? 800 : cellWeight,
                        boxShadow: isCurrent && hasStep ? `0 0 16px ${sc?.border}80, inset 0 0 8px ${sc?.border}40` : cellShadow,
                        transition: 'all 0.15s ease',
                        transform: isCurrent && hasStep ? 'scale(1.05)' : 'scale(1)',
                      }}>
                        {hasStep ? cellContent : (
                          <span style={{ fontSize: '8px', color: '#E2E8F0' }}>—</span>
                        )}
                      </div>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Legend */}
      <div style={{
        display: 'flex',
        gap: '16px',
        marginTop: '12px',
        flexWrap: 'wrap',
        borderTop: '1px solid #E2E8F0',
        paddingTop: '10px',
      }}>
        {/* Step legend */}
        <div style={{ display: 'flex', gap: '6px', alignItems: 'center', flexWrap: 'wrap' }}>
          {STEP_COLORS.map((s, i) => (
            <div key={i} style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
              <div style={{
                width: '12px', height: '12px',
                background: s.active,
                border: `1px solid ${s.border}`,
                borderRadius: '3px',
              }} />
              <span style={{ fontSize: '8px', color: '#475569', fontFamily: 'monospace' }}>
                {s.label}: {s.name}
              </span>
            </div>
          ))}
        </div>

        {/* State legend */}
        <div style={{ display: 'flex', gap: '8px', alignItems: 'center', marginLeft: 'auto' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
            <div style={{ width: '12px', height: '12px', background: '#FCD34D', border: '2px solid #F59E0B', borderRadius: '3px' }} />
            <span style={{ fontSize: '8px', color: '#475569', fontFamily: 'monospace' }}>⚡ Active (current)</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
            <div style={{ width: '12px', height: '12px', background: '#93C5FD', border: '2px solid #3B82F6', borderRadius: '3px' }} />
            <span style={{ fontSize: '8px', color: '#475569', fontFamily: 'monospace' }}>⚡ Simultaneous</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
            <div style={{ width: '12px', height: '12px', background: '#D1FAE5', border: '1px solid #10B98180', borderRadius: '3px' }} />
            <span style={{ fontSize: '8px', color: '#475569', fontFamily: 'monospace' }}>✓ Done</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
            <div style={{ width: '12px', height: '12px', background: '#F8FAFC', border: '1px dashed #CBD5E1', borderRadius: '3px' }} />
            <span style={{ fontSize: '8px', color: '#475569', fontFamily: 'monospace' }}>Scheduled</span>
          </div>
        </div>
      </div>

      {/* NPU Hardware Insight - Column-Wise Execution */}
      <div style={{
        marginTop: '10px',
        padding: '10px 12px',
        background: 'linear-gradient(135deg, #0F172A 0%, #1E293B 100%)',
        border: '2px solid #F59E0B',
        borderRadius: '8px',
        fontSize: '8px',
        color: '#F1F5F9',
        fontFamily: 'monospace',
        lineHeight: 1.6,
      }}>
        <div style={{ fontWeight: 900, marginBottom: '6px', color: '#FCD34D', fontSize: '9px' }}>⚡ COLUMN-WISE PARALLEL EXECUTION</div>
        <div style={{ background: '#1E293B', padding: '6px', borderRadius: '4px', marginBottom: '6px', border: '1px solid #F59E0B' }}>
          <strong style={{ color: '#FCD34D' }}>▼ CYCLE {currentCol}</strong>: {simultaneousCells.length} operations execute <strong style={{ color: '#FCD34D' }}>IN PARALLEL</strong>
        </div>
        <div style={{ marginBottom: '4px' }}>
          <strong>Operations:</strong> {simultaneousCells.map(c => `Row${c.row}-${STEP_COLORS[c.step-1].label}`).join(' + ')}
        </div>
        <div style={{ marginBottom: '4px' }}>
          <strong>Hardware Units Active:</strong> {simultaneousCells.length} / 4 softmax units
        </div>
        <div style={{ marginTop: '6px', fontSize: '7px', color: '#CBD5E1', fontStyle: 'italic' }}>
          ✓ All highlighted cells in this column execute simultaneously in real NPU hardware
        </div>
      </div>
    </div>
  )
}
