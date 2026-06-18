import React from 'react'
import type { CycleSnapshot } from '../types/simulation'

interface Props {
  snapshot: CycleSnapshot | null
  matrixA: number[][]
  matrixB: number[][]
  matrixC: number[][]
  selectedPE?: [number, number] | null
}

export default function MatrixVisualization({ snapshot, matrixA, matrixB, matrixC, selectedPE }: Props) {
  if (!snapshot) {
    return (
      <div style={{ padding: '20px', textAlign: 'center', color: '#64748B', fontFamily: 'monospace', fontSize: '11px' }}>
        Run simulation to see matrices
      </div>
    )
  }

  // For Attention: use default Q, K, and V matrices if A and B are empty
  let displayMatrixA = matrixA && matrixA.length > 0 ? matrixA : [
    [0.5, 0.2, 0.8, 0.1],
    [0.3, 0.6, 0.4, 0.9],
    [0.7, 0.1, 0.5, 0.3],
    [0.2, 0.8, 0.2, 0.6],
  ]
  
  let displayMatrixB = matrixB && matrixB.length > 0 ? matrixB : [
    [0.4, 0.5, 0.2, 0.7],
    [0.6, 0.3, 0.8, 0.1],
    [0.1, 0.7, 0.4, 0.5],
    [0.9, 0.2, 0.6, 0.3],
  ]

  // Default V matrix for Attention Phase C
  let displayMatrixV = [
    [0.3, 0.4, 0.5, 0.6],
    [0.7, 0.8, 0.9, 1.0],
    [0.1, 0.2, 0.3, 0.4],
    [0.5, 0.6, 0.7, 0.8],
  ]

  if (!snapshot || !displayMatrixA || !displayMatrixB || !matrixC) {
    return (
      <div style={{ padding: '20px', textAlign: 'center', color: '#64748B', fontFamily: 'monospace', fontSize: '11px' }}>
        Run simulation to see matrices
      </div>
    )
  }

  // Extract active indices from current snapshot (simultaneous PE firing)
  const kStep = snapshot.k_step ?? 0
  const actionType = snapshot.action_type
  const activePEs = snapshot.pe_states.filter(pe => pe.active)

  // For simultaneous execution: highlight all active rows/columns/cells
  let activeRowSet = new Set<number>()
  let activeColSet = new Set<number>()
  let activeCellSet = new Set<string>()

  // For PE selection: highlight specific cells
  let selectedCellSetA = new Set<string>()
  let selectedCellSetB = new Set<string>()

  if (selectedPE) {
    // Highlight A[PE_row][k_step]
    selectedCellSetA.add(`${selectedPE[0]}-${kStep}`)
    // Highlight B[k_step][PE_col]
    selectedCellSetB.add(`${kStep}-${selectedPE[1]}`)
  }

  if (actionType === 'mac' && snapshot.phase === 'compute') {
    // Highlight column k of A (the current k-step column being multiplied)
    activeColSet.add(kStep)
    // Highlight row k of B (the current k-step row being multiplied)
    activeRowSet.add(kStep)
    // Highlight all output cells being computed
    activePEs.forEach(pe => activeCellSet.add(`${pe.pe_id[0]}-${pe.pe_id[1]}`))
  } else if (actionType === 'writeback') {
    // Highlight all cells being written back
    activePEs.forEach(pe => activeCellSet.add(`${pe.pe_id[0]}-${pe.pe_id[1]}`))
  }

  // For Accumulator: 
  // - During load: not yet in SRAM (stays in PE registers)
  // - During compute: show partial sums in PE registers
  // - During writeback: write from PE to SRAM
  // - During store: output in SRAM
  let displayAccumulator = matrixC.map(row => row.map(() => 0))
  let showAccumulator = false

  if (snapshot.phase === 'compute' && snapshot.partial_sum && displayAccumulator.length > 0) {
    // Show partial sums in PE registers during computation
    showAccumulator = true
    activePEs.forEach(pe => {
      const row = pe.pe_id[0]
      const col = pe.pe_id[1]
      if (displayAccumulator[row] && displayAccumulator[row][col] !== undefined) {
        displayAccumulator[row][col] = pe.accumulator
      }
    })
  } else if (snapshot.phase === 'writeback' || snapshot.phase === 'store') {
    // Show final values after writeback to SRAM
    showAccumulator = true
    displayAccumulator = [...matrixC]
  }

  const renderMatrix = (
    matrix: number[][],
    title: string,
    highlightRows: Set<number> = new Set(),
    highlightCols: Set<number> = new Set(),
    highlightCells: Set<string> = new Set(),
    selectedCells: Set<string> = new Set(),
    color: string = '#3B82F6'
  ) => {
    if (!matrix || matrix.length === 0 || !matrix[0]) {
      return (
        <div style={{ marginBottom: '16px' }}>
          <div style={{ fontSize: '10px', color: '#64748B', fontFamily: 'monospace', fontWeight: 600, marginBottom: '6px' }}>
            {title}
          </div>
          <div style={{ padding: '8px', background: '#F8FAFC', borderRadius: '4px', fontSize: '10px', color: '#94A3B8' }}>
            No data
          </div>
        </div>
      )
    }

    const rows = matrix.length
    const cols = matrix[0].length
    const cellSize = Math.min(24, Math.floor(200 / Math.max(rows, cols)))

    return (
      <div style={{ marginBottom: '16px' }}>
        <div style={{ fontSize: '10px', color: '#64748B', fontFamily: 'monospace', fontWeight: 600, marginBottom: '6px' }}>
          {title} ({rows}×{cols})
        </div>
        <div style={{
          display: 'grid',
          gridTemplateColumns: `repeat(${cols}, ${cellSize}px)`,
          gap: '2px',
          background: '#F8FAFC',
          padding: '6px',
          borderRadius: '4px',
          border: '1px solid #E2E8F0',
        }}>
          {matrix.map((row, i) =>
            row.map((val, j) => {
              const isRowHighlight = highlightRows.has(i)
              const isColHighlight = highlightCols.has(j)
              const isCellHighlight = highlightCells.has(`${i}-${j}`)
              const isSelected = selectedCells.has(`${i}-${j}`) || selectedCells.has(`B-${i}-${j}`)
              
              let bgColor = '#FFFFFF'
              let textColor = '#64748B'
              let borderColor = 'transparent'
              
              if (isSelected) {
                bgColor = '#F3E8FF'
                textColor = '#3730A3'
                borderColor = '#9333EA'
              } else if (isCellHighlight) {
                bgColor = color
                textColor = '#fff'
              } else if (isRowHighlight || isColHighlight) {
                bgColor = color + '22'
                textColor = color
              }

              return (
                <div
                  key={`${i}-${j}`}
                  style={{
                    width: cellSize,
                    height: cellSize,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    background: bgColor,
                    color: textColor,
                    fontSize: Math.max(8, cellSize / 2.5),
                    fontFamily: 'monospace',
                    borderRadius: '2px',
                    fontWeight: isSelected ? 700 : isCellHighlight ? 600 : 400,
                    border: isSelected ? '2px solid ' + borderColor : '1px solid transparent',
                  }}
                  title={`[${i}][${j}] = ${val}`}
                >
                  {val.toFixed(1)}
                </div>
              )
            })
          )}
        </div>
      </div>
    )
  }

  const isLoadPhase = snapshot.phase === 'load'
  const isComputePhase = snapshot.phase === 'compute'
  const dmaProgress = snapshot.dma_progress || 0

  return (
    <div style={{ padding: '12px', background: '#FFFFFF' }}>
      <div style={{ fontSize: '11px', color: '#1E293B', fontFamily: 'monospace', fontWeight: 600, marginBottom: '12px' }}>
        Matrix Visualization
      </div>

      {/* DRAM to SRAM Data Movement Animation */}
      {isLoadPhase && (
        <div style={{ marginBottom: '16px' }}>
          <div style={{ fontSize: '10px', fontWeight: 600, color: '#64748B', marginBottom: '8px' }}>
            📦 Data Loading: DRAM → SRAM
          </div>

          <div style={{
            display: 'flex',
            alignItems: 'center',
            gap: '12px',
            padding: '12px',
            background: '#F8FAFC',
            borderRadius: '6px',
            marginBottom: '8px',
          }}>
            {/* DRAM */}
            <div style={{
              padding: '8px 12px',
              background: '#FEE2E2',
              border: '2px solid #F87171',
              borderRadius: '4px',
              fontSize: '10px',
              fontWeight: 600,
              color: '#991B1B',
              minWidth: '60px',
              textAlign: 'center',
            }}>
              DRAM
            </div>

            {/* Animated Arrow */}
            <div style={{
              flex: 1,
              height: '4px',
              background: '#E2E8F0',
              borderRadius: '2px',
              position: 'relative',
              overflow: 'hidden',
            }}>
              <div style={{
                height: '100%',
                background: 'linear-gradient(90deg, #3B82F6, #0EA5E9)',
                width: `${dmaProgress * 100}%`,
                transition: 'width 0.3s ease',
                borderRadius: '2px',
                boxShadow: '0 0 8px rgba(59, 130, 246, 0.6)',
              }} />
            </div>

            {/* SRAM */}
            <div style={{
              padding: '8px 12px',
              background: '#ECFDF5',
              border: '2px solid #10B981',
              borderRadius: '4px',
              fontSize: '10px',
              fontWeight: 600,
              color: '#065F46',
              minWidth: '60px',
              textAlign: 'center',
            }}>
              SRAM
            </div>
          </div>

          {/* Loading Details */}
          <div style={{
            fontSize: '9px',
            color: '#64748B',
            padding: '8px',
            background: '#F1F5F9',
            borderRadius: '4px',
          }}>
            <div>📥 Matrix A: {matrixA.length}×{matrixA[0]?.length || 0}</div>
            <div>⚖️ Matrix B: {matrixB.length}×{matrixB[0]?.length || 0}</div>
            <div>✓ Progress: {Math.round(dmaProgress * 100)}%</div>
          </div>
        </div>
      )}
      
      {/* Phase A (QK_T) or non-attention: show Q and K matrices */}
      {snapshot.attention_phase !== 'SV' && (
        <>
          {/* Matrix A - highlight active column (k-step) */}
          {renderMatrix(displayMatrixA, 'Matrix A (Q / Activations)', new Set(), activeColSet, new Set(), selectedCellSetA, '#F97316')}

          {/* Matrix B - highlight active row (k-step) */}
          {renderMatrix(displayMatrixB, 'Matrix B (K / Weights)', activeRowSet, new Set(), new Set(), selectedCellSetB, '#60A5FA')}
        </>
      )}
      
      {/* Phase C (SV): show Attention Weights and V matrices */}
      {snapshot.attention_phase === 'SV' && (
        <>
          {/* Attention Weights - from softmax output (intermediate result) */}
          {renderMatrix(
            snapshot.buffers?.output?.data ?? displayMatrixA, 
            '⚡ Attention Weights (from Softmax)', 
            new Set(), 
            activeColSet, 
            new Set(), 
            selectedCellSetA, 
            '#F59E0B'
          )}

          {/* Matrix V - highlight active row (k-step) */}
          {renderMatrix(
            snapshot.buffers?.V?.data ?? displayMatrixV, 
            '📊 Matrix V (Values)', 
            activeRowSet, 
            new Set(), 
            new Set(), 
            selectedCellSetB, 
            '#8B5CF6'
          )}
        </>
      )}
      
      {/* Accumulator - only show during compute, writeback, and store phases */}
      {showAccumulator && (
        <div>
          <div style={{ fontSize: '9px', color: '#94A3B8', marginBottom: '4px', fontFamily: 'monospace' }}>
            {snapshot.phase === 'compute' ? '📊 PE Accumulators (in PE registers)' : '📊 Accumulator (in SRAM)'}
          </div>
          {renderMatrix(displayAccumulator, '', new Set(), new Set(), activeCellSet, new Set(), '#10B981')}
        </div>
      )}
      
      {/* Legend */}
      <div style={{
        display: 'flex',
        gap: '12px',
        padding: '8px',
        background: '#F8FAFC',
        borderRadius: '4px',
        fontSize: '9px',
        fontFamily: 'monospace',
        color: '#64748B',
        flexWrap: 'wrap',
      }}>
        {snapshot.attention_phase === 'SV' ? (
          <>
            <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
              <div style={{ width: '10px', height: '10px', background: '#F59E0B', borderRadius: '2px' }} />
              Attention Weights
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
              <div style={{ width: '10px', height: '10px', background: '#8B5CF6', borderRadius: '2px' }} />
              V Matrix
            </div>
          </>
        ) : (
          <>
            <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
              <div style={{ width: '10px', height: '10px', background: '#F97316', borderRadius: '2px' }} />
              Row (A)
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
              <div style={{ width: '10px', height: '10px', background: '#60A5FA', borderRadius: '2px' }} />
              Column (B)
            </div>
          </>
        )}
        <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          <div style={{ width: '10px', height: '10px', background: '#10B981', borderRadius: '2px' }} />
          Accumulator
        </div>
      </div>
    </div>
  )
}
