import React, { useState, useEffect } from 'react'
import type { CycleSnapshot } from '../types/simulation'

interface Props {
  snapshot: CycleSnapshot | null
  inputData?: number[][][]
  filterData?: number[][][][]
  stride?: number
  padding?: number
  patchSequence?: Array<{
    position: [number, number]
    im2col_row: number
    values: number[][][]
    channels: number
    kernel_size: [number, number]
  }>
  im2colMatrix?: number[][]
  weightsMatrix?: number[][]
  selectedPE?: [number, number] | null
}

export default function Conv2DVisualization({
  snapshot,
  inputData,
  filterData,
  stride = 1,
  padding = 0,
  patchSequence,
  im2colMatrix,
  weightsMatrix,
  selectedPE,
}: Props) {
  if (!snapshot) {
    return (
      <div style={{ padding: '20px', textAlign: 'center', color: '#64748B', fontFamily: 'monospace', fontSize: '11px' }}>
        Run simulation to see Conv2D visualization
      </div>
    )
  }

  // Default data if not provided
  const input = inputData || [
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    [[10, 11, 12], [13, 14, 15], [16, 17, 18]],
    [[19, 20, 21], [22, 23, 24], [25, 26, 27]],
  ]

  const filter = filterData || [
    [[[1, 0], [0, 1]], [[-1, 0], [0, -1]], [[0.5, 0.5], [0.5, 0.5]]],
    [[[0, 1], [1, 0]], [[0, -1], [-1, 0]], [[0.5, -0.5], [-0.5, 0.5]]],
  ]

  const [C_in, H, W] = [input.length, input[0].length, input[0][0].length]
  const [C_out, _C_in, kH, kW] = [filter.length, filter[0].length, filter[0][0].length, filter[0][0][0].length]
  const H_out = Math.floor((H + 2 * padding - kH) / stride + 1)
  const W_out = Math.floor((W + 2 * padding - kW) / stride + 1)

  const isLoadPhase = snapshot.phase === 'load'
  const isComputePhase = snapshot.phase === 'compute'
  const dmaProgress = snapshot.dma_progress || 0
  const kStep = snapshot.k_step ?? 0

  return (
    <div style={{ padding: '12px', background: '#FFFFFF', borderRadius: '8px', border: '1px solid #E2E8F0' }}>
      <div style={{ fontSize: '11px', fontWeight: 600, color: '#1E293B', marginBottom: '12px' }}>
        Conv2D Dataflow Visualization
      </div>

      {/* Phase Indicator */}
      <div style={{
        padding: '8px 12px',
        background: isLoadPhase ? '#EFF6FF' : isComputePhase ? '#F0FDF4' : '#FEF3C7',
        border: `1px solid ${isLoadPhase ? '#3B82F6' : isComputePhase ? '#10B981' : '#F59E0B'}`,
        borderRadius: '4px',
        marginBottom: '16px',
        fontSize: '10px',
        fontFamily: 'monospace',
        color: isLoadPhase ? '#1E40AF' : isComputePhase ? '#065F46' : '#92400E',
      }}>
        <strong>Phase:</strong> {snapshot.phase.toUpperCase()}
        {isLoadPhase && ` · Loading data (${Math.round(dmaProgress * 100)}%)`}
        {isComputePhase && ` · k-step ${snapshot.k_step}`}
      </div>

      {/* Input Data Display */}
      <div style={{ marginBottom: '12px' }}>
        <div style={{ fontSize: '9px', fontWeight: 600, color: '#64748B', marginBottom: '6px' }}>
          📊 Input Data ({C_in} channels, {H}×{W} spatial)
        </div>
        <div style={{ fontSize: '7px', color: '#94A3B8', marginBottom: '6px' }}>
          <strong>Channels = Color layers:</strong> Ch0=Red, Ch1=Green, Ch2=Blue (for RGB images)
        </div>

        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          {input.map((channel, chIdx) => (
            <div key={chIdx}>
              <div style={{ fontSize: '8px', color: '#64748B', marginBottom: '3px', fontWeight: 600 }}>
                Channel {chIdx} {chIdx === 0 ? '(Red)' : chIdx === 1 ? '(Green)' : chIdx === 2 ? '(Blue)' : ''}
              </div>
              <div style={{
                display: 'grid',
                gridTemplateColumns: `repeat(${channel[0].length}, 24px)`,
                gap: '1px',
                padding: '4px',
                background: '#F8FAFC',
                borderRadius: '4px',
                border: '1px solid #E2E8F0',
              }}>
                {channel.map((row, rIdx) =>
                  row.map((val, cIdx) => (
                    <div
                      key={`${rIdx}-${cIdx}`}
                      style={{
                        width: '24px',
                        height: '24px',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        background: chIdx === 0 ? '#FEE2E2' : chIdx === 1 ? '#DCFCE7' : chIdx === 2 ? '#DBEAFE' : '#E0E7FF',
                        border: chIdx === 0 ? '1px solid #F87171' : chIdx === 1 ? '1px solid #10B981' : chIdx === 2 ? '1px solid #3B82F6' : '1px solid #818CF8',
                        borderRadius: '2px',
                        fontSize: '8px',
                        fontWeight: 600,
                        color: '#3730A3',
                      }}
                    >
                      {val}
                    </div>
                  ))
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Filter Data Display */}
      <div style={{ marginBottom: '12px' }}>
        <div style={{ fontSize: '9px', fontWeight: 600, color: '#64748B', marginBottom: '6px' }}>
          🔧 Filter ({C_out} output channels, {C_in} input channels, {kH}×{kW} kernel)
        </div>
        <div style={{ fontSize: '7px', color: '#94A3B8', marginBottom: '6px' }}>
          <strong>Output channels:</strong> {C_out} different patterns detected (e.g., edges, textures)
          <br />
          <strong>Input channels:</strong> {C_in} channels the filter looks at (RGB)
          <br />
          <strong>Kernel:</strong> {kH}×{kW} spatial size sliding across image
        </div>

        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', maxHeight: '180px', overflowY: 'auto' }}>
          {filter.map((outCh, outIdx) => (
            <div key={outIdx}>
              <div style={{ fontSize: '8px', color: '#64748B', marginBottom: '3px', fontWeight: 600 }}>
                Out Ch {outIdx}
              </div>
              <div style={{ display: 'flex', gap: '3px' }}>
                {outCh.map((inCh, inIdx) => (
                  <div key={inIdx}>
                    <div style={{ fontSize: '7px', color: '#94A3B8', marginBottom: '2px' }}>In {inIdx}</div>
                    <div style={{
                      display: 'grid',
                      gridTemplateColumns: `repeat(${inCh[0].length}, 20px)`,
                      gap: '1px',
                      padding: '2px',
                      background: '#FEE2E2',
                      borderRadius: '3px',
                      border: '1px solid #F87171',
                    }}>
                      {inCh.map((row, rIdx) =>
                        row.map((val, cIdx) => (
                          <div
                            key={`${rIdx}-${cIdx}`}
                            style={{
                              width: '20px',
                              height: '20px',
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                              background: '#FFFFFF',
                              border: '1px solid #F87171',
                              borderRadius: '1px',
                              fontSize: '7px',
                              fontWeight: 600,
                              color: '#991B1B',
                            }}
                          >
                            {val.toFixed(1)}
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Compute Phase Matrix Highlighting */}
      {isComputePhase && weightsMatrix && im2colMatrix && (
        <div style={{ marginBottom: '20px' }}>
          <div style={{ fontSize: '10px', fontWeight: 600, color: '#64748B', marginBottom: '8px' }}>
            � Matrix Multiplication (k-step {kStep})
          </div>
          <div style={{ fontSize: '8px', color: '#94A3B8', marginBottom: '12px' }}>
            Filter row {kStep} × all im2col columns → Accumulator
          </div>

          <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
            {/* Filter Matrix */}
            <div>
              <div style={{ fontSize: '9px', color: '#64748B', marginBottom: '4px', fontWeight: 600 }}>
                Filter (Weights)
              </div>
              <div style={{
                display: 'grid',
                gridTemplateColumns: `repeat(${weightsMatrix[0]?.length || 4}, 25px)`,
                gap: '1px',
                padding: '4px',
                background: '#F8FAFC',
                borderRadius: '4px',
                border: '1px solid #E2E8F0',
              }}>
                {weightsMatrix.map((row, rIdx) =>
                  row.map((val, cIdx) => {
                    const isSelected = selectedPE && rIdx === selectedPE[0] && cIdx === snapshot.k_step
                    return (
                      <div
                        key={`${rIdx}-${cIdx}`}
                        style={{
                          width: '25px',
                          height: '25px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          background: isSelected ? '#F3E8FF' : cIdx < 4 ? '#FEE2E2' : cIdx < 8 ? '#DCFCE7' : '#DBEAFE',
                          border: isSelected ? '2px solid #9333EA' : cIdx < 4 ? '1px solid #F87171' : cIdx < 8 ? '1px solid #10B981' : '1px solid #3B82F6',
                          borderRadius: '1px',
                          fontSize: '8px',
                          fontWeight: isSelected ? 700 : 600,
                          color: '#3730A3',
                        }}
                        title={`[${rIdx}][${cIdx}] = ${val}`}
                      >
                        {val.toFixed(1)}
                      </div>
                    )
                  })
                )}
              </div>
            </div>

            {/* im2col Matrix */}
            <div>
              <div style={{ fontSize: '9px', color: '#64748B', marginBottom: '4px', fontWeight: 600 }}>
                im2col (Input)
              </div>
              <div style={{
                display: 'grid',
                gridTemplateColumns: `repeat(${im2colMatrix[0]?.length || 4}, 25px)`,
                gap: '1px',
                padding: '4px',
                background: '#F8FAFC',
                borderRadius: '4px',
                border: '1px solid #E2E8F0',
              }}>
                {im2colMatrix.map((row, rIdx) =>
                  row.map((val, cIdx) => {
                    const isSelected = selectedPE && rIdx === snapshot.k_step && cIdx === selectedPE[1]
                    return (
                      <div
                        key={`${rIdx}-${cIdx}`}
                        style={{
                          width: '25px',
                          height: '25px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          background: isSelected ? '#F3E8FF' : rIdx < 4 ? '#FEE2E2' : rIdx < 8 ? '#DCFCE7' : '#DBEAFE',
                          border: isSelected ? '2px solid #9333EA' : rIdx < 4 ? '1px solid #F87171' : rIdx < 8 ? '1px solid #10B981' : '1px solid #3B82F6',
                          borderRadius: '1px',
                          fontSize: '8px',
                          fontWeight: isSelected ? 700 : 600,
                          color: '#3730A3',
                        }}
                        title={`[${rIdx}][${cIdx}] = ${val}`}
                      >
                        {val.toFixed(0)}
                      </div>
                    )
                  })
                )}
              </div>
            </div>

            {/* Accumulator */}
            <div>
              <div style={{ fontSize: '9px', color: '#64748B', marginBottom: '4px', fontWeight: 600 }}>
                Accumulator (PE registers)
              </div>
              <div style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(4, 25px)',
                gap: '1px',
                padding: '4px',
                background: '#F8FAFC',
                borderRadius: '4px',
                border: '1px solid #E2E8F0',
              }}>
                {Array(4).fill(0).map((_, rIdx) =>
                  Array(4).fill(0).map((_, cIdx) => {
                    const peState = snapshot.pe_states.find(pe => pe.pe_id[0] === rIdx && pe.pe_id[1] === cIdx)
                    const isActive = peState?.active
                    const accumulator = peState?.accumulator || 0
                    const isSelected = selectedPE && selectedPE[0] === rIdx && selectedPE[1] === cIdx

                    return (
                      <div
                        key={`${rIdx}-${cIdx}`}
                        style={{
                          width: '25px',
                          height: '25px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          background: isSelected ? '#F3E8FF' : isActive ? '#10B981' : '#FFFFFF',
                          border: isSelected ? '2px solid #9333EA' : isActive ? '2px solid #059669' : '1px solid #E2E8F0',
                          borderRadius: '1px',
                          fontSize: '8px',
                          fontWeight: isSelected ? 700 : isActive ? 700 : 600,
                          color: isSelected ? '#3730A3' : isActive ? '#FFFFFF' : '#3730A3',
                        }}
                        title={`PE[${rIdx}][${cIdx}] = ${accumulator.toFixed(2)}`}
                      >
                        {isActive ? accumulator.toFixed(1) : '0'}
                      </div>
                    )
                  })
                )}
              </div>
            </div>
          </div>

          {/* Multiplication explanation with running accumulation */}
          <div style={{
            marginTop: '12px',
            padding: '8px',
            background: '#F0FDF4',
            borderRadius: '4px',
            fontSize: '8px',
            color: '#065F46',
            border: '1px solid #10B981',
          }}>
            <strong>🔢 Current Operation (k-step {kStep}):</strong>
            <br />
            All {snapshot.active_pe_count} PEs multiply filter row {kStep} with im2col column {kStep}
            <br />
            <br />
            <strong>Running Accumulation:</strong>
            <br />
            Each PE accumulates: <code style={{ background: '#FFFFFF', padding: '2px 4px', borderRadius: '2px' }}>
              accumulator += filter[row][{kStep}] × im2col[{kStep}][col]
            </code>
            <br />
            <br />
            <strong>Example:</strong> PE[0][0] computes output[0][0]
            <br />
            • Multiplies: filter[0][{kStep}] × im2col[{kStep}][0]
            <br />
            • Adds to: accumulator[0][0]
            <br />
            • After all k-steps: accumulator[0][0] = final output[0][0]
          </div>

          {/* Visual representation of which elements are being multiplied */}
          <div style={{
            marginTop: '12px',
            padding: '8px',
            background: '#EFF6FF',
            borderRadius: '4px',
            fontSize: '8px',
            color: '#1E40AF',
            border: '1px solid #3B82F6',
          }}>
            <strong>📍 Highlighted Elements:</strong>
            <br />
            🟨 Yellow = Currently being multiplied at k-step {kStep}
            <br />
            🟩 Green = Active PEs accumulating results
            <br />
            <br />
            <strong>Data Flow:</strong> Filter row {kStep} → × → im2col column {kStep} → → Accumulator (PE registers)
          </div>
        </div>
      )}
    </div>
  )
}
