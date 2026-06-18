import React, { useState } from 'react'
import Conv2DIm2colAnimation from './Conv2DIm2colAnimation'

interface Props {
  inputData?: number[][][]
  filterData?: number[][][][]
  im2colMatrix?: number[][]
  weightsMatrix?: number[][]
  onAnimationComplete?: () => void
  isReplaying?: boolean
  onReplay?: () => void
  onStartNpu?: () => void
  showCompletionOverlay?: boolean
}

export default function Conv2DPreprocessing({
  inputData,
  filterData,
  im2colMatrix,
  weightsMatrix,
  onAnimationComplete,
  isReplaying = false,
  onReplay,
  onStartNpu,
  showCompletionOverlay = false,
}: Props) {
  const [showAnimation, setShowAnimation] = useState(true)
  if (!im2colMatrix || !weightsMatrix) {
    return null
  }

  // Default data if not provided
  const input = inputData || [
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    [[10, 11, 12], [13, 14, 15], [16, 17, 18]],
    [[19, 20, 21], [22, 23, 24], [25, 26, 27]],
  ]

  const [C_in, H, W] = [input.length, input[0].length, input[0][0].length]
  const [C_out, _C_in, kH, kW] = [2, 3, 2, 2] // Default filter shape

  return (
    <div style={{
      padding: '12px',
      background: '#FFFFFF',
      borderRadius: '8px',
      border: '1px solid #E2E8F0',
      marginBottom: '12px',
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
        <div style={{ fontSize: '11px', fontWeight: 600, color: '#1E293B' }}>
          📋 Data Preprocessing (CPU Operation - Before Simulation)
        </div>
        <button
          onClick={() => setShowAnimation(!showAnimation)}
          style={{
            padding: '4px 8px',
            background: showAnimation ? '#3B82F6' : '#64748B',
            color: '#FFFFFF',
            border: 'none',
            borderRadius: '4px',
            fontSize: '8px',
            cursor: 'pointer',
          }}
        >
          {showAnimation ? '🎬 Animation' : '📊 Static'}
        </button>
      </div>

      {/* Animation View */}
      {showAnimation ? (
        <div style={{ position: 'relative' }}>
          <Conv2DIm2colAnimation im2colMatrix={im2colMatrix} onAnimationComplete={onAnimationComplete} isReplaying={isReplaying} />
          
          {/* Completion Overlay */}
          {showCompletionOverlay && !isReplaying && (
            <div style={{
              position: 'absolute',
              top: 0,
              left: 0,
              right: 0,
              bottom: 0,
              background: 'rgba(16, 185, 129, 0.95)',
              borderRadius: '8px',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '16px',
              padding: '24px',
              zIndex: 10,
            }}>
              <div style={{ fontSize: '14px', fontWeight: 700, color: '#FFFFFF', textAlign: 'center', marginBottom: '8px' }}>
                CPU preprocessing complete
              </div>
              <div style={{ fontSize: '12px', color: '#ECFDF5', textAlign: 'center', marginBottom: '16px' }}>
                Click Play to start NPU simulation
              </div>
              <div style={{ display: 'flex', gap: '12px' }}>
                <button
                  onClick={onStartNpu}
                  style={{
                    padding: '10px 20px',
                    background: '#FFFFFF',
                    border: 'none',
                    borderRadius: '6px',
                    color: '#059669',
                    fontSize: '12px',
                    fontWeight: 600,
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                  }}
                >
                  ▶ Start NPU Simulation
                </button>
                <button
                  onClick={onReplay}
                  style={{
                    padding: '10px 20px',
                    background: 'rgba(255, 255, 255, 0.2)',
                    border: '1px solid #FFFFFF',
                    borderRadius: '6px',
                    color: '#FFFFFF',
                    fontSize: '12px',
                    fontWeight: 600,
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                  }}
                >
                  ↻ Replay CPU Preprocessing
                </button>
              </div>
            </div>
          )}
        </div>
      ) : (
        <>
          {/* Step 1: Input im2col Transformation */}
          <div style={{ marginBottom: '12px' }}>
            <div style={{ fontSize: '9px', fontWeight: 600, color: '#64748B', marginBottom: '6px' }}>
              Step 1: Input im2col Transformation
            </div>
            <div style={{ fontSize: '8px', color: '#94A3B8', marginBottom: '6px' }}>
              3D input tensor (C_in, H, W) → 2D im2col matrix (C_in×kH×kW, H_out×W_out)
            </div>

            <div style={{ display: 'flex', gap: '12px', alignItems: 'center', marginBottom: '8px', flexWrap: 'wrap' }}>
              {/* Input Channels */}
              <div>
                <div style={{ fontSize: '8px', color: '#64748B', marginBottom: '4px', fontWeight: 600 }}>
                  Input ({C_in}×{H}×{W})
                </div>
                <div style={{ display: 'flex', gap: '4px' }}>
                  {input.map((channel, chIdx) => (
                    <div key={chIdx}>
                      <div style={{ fontSize: '7px', color: '#64748B', marginBottom: '2px', fontWeight: 600 }}>
                        Ch{chIdx}
                      </div>
                      <div style={{
                        display: 'grid',
                        gridTemplateColumns: `repeat(${channel[0].length}, 20px)`,
                        gap: '1px',
                        padding: '2px',
                        background: chIdx === 0 ? '#FEE2E2' : chIdx === 1 ? '#DCFCE7' : '#DBEAFE',
                        borderRadius: '3px',
                        border: `1px solid ${chIdx === 0 ? '#F87171' : chIdx === 1 ? '#10B981' : '#3B82F6'}`,
                      }}>
                        {channel.map((row, rIdx) =>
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
                                border: '1px solid #D1D5DB',
                                borderRadius: '1px',
                                fontSize: '7px',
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

              {/* Arrow */}
              <div style={{ fontSize: '20px', color: '#64748B' }}>→</div>

              {/* im2col Matrix */}
              <div>
                <div style={{ fontSize: '8px', color: '#64748B', marginBottom: '4px', fontWeight: 600 }}>
                  im2col ({im2colMatrix.length}×{im2colMatrix[0]?.length})
                </div>
                <div style={{
                  display: 'grid',
                  gridTemplateColumns: `repeat(${im2colMatrix[0]?.length || 4}, 16px)`,
                  gap: '1px',
                  padding: '2px',
                  background: '#F8FAFC',
                  borderRadius: '3px',
                  border: '1px solid #E2E8F0',
                  maxHeight: '120px',
                  overflowY: 'auto',
                }}>
                  {im2colMatrix.map((row, rIdx) =>
                    row.map((val, cIdx) => (
                      <div
                        key={`${rIdx}-${cIdx}`}
                        style={{
                          width: '16px',
                          height: '16px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          background: rIdx < 4 ? '#FEE2E2' : rIdx < 8 ? '#DCFCE7' : '#DBEAFE',
                          border: rIdx < 4 ? '1px solid #F87171' : rIdx < 8 ? '1px solid #10B981' : '1px solid #3B82F6',
                          borderRadius: '1px',
                          fontSize: '6px',
                          fontWeight: 600,
                          color: '#3730A3',
                        }}
                        title={`Row ${rIdx} (Ch${Math.floor(rIdx / 4)}), Col ${cIdx}`}
                      >
                        {val.toFixed(0)}
                      </div>
                    ))
                  )}
                </div>
                <div style={{ fontSize: '7px', color: '#94A3B8', marginTop: '2px' }}>
                  Rows 0-3: Ch0 | Rows 4-7: Ch1 | Rows 8-11: Ch2
                </div>
              </div>
            </div>

            <div style={{
              fontSize: '8px',
              color: '#059669',
              padding: '4px',
              background: '#F0FDF4',
              borderRadius: '3px',
              border: '1px solid #10B981',
            }}>
              ✓ Flattens all 3 channels into one matrix for NPU processing
            </div>
          </div>

          {/* Step 2: Filter Flattening */}
          <div style={{ marginBottom: '8px' }}>
            <div style={{ fontSize: '9px', fontWeight: 600, color: '#64748B', marginBottom: '6px' }}>
              Step 2: Filter Flattening
            </div>
            <div style={{ fontSize: '8px', color: '#94A3B8', marginBottom: '6px' }}>
              4D filter (C_out, C_in, kH, kW) → 2D filter matrix (C_out, C_in×kH×kW)
            </div>

            <div style={{ display: 'flex', gap: '12px', alignItems: 'center', flexWrap: 'wrap' }}>
              {/* Filter Structure */}
              <div>
                <div style={{ fontSize: '8px', color: '#64748B', marginBottom: '4px', fontWeight: 600 }}>
                  Filter ({C_out}×{C_in}×{kH}×{kW})
                </div>
                <div style={{ fontSize: '7px', color: '#94A3B8', marginBottom: '2px' }}>
                  {C_out} output channels
                </div>
              </div>

              {/* Arrow */}
              <div style={{ fontSize: '20px', color: '#64748B' }}>→</div>

              {/* Filter Matrix */}
              <div>
                <div style={{ fontSize: '8px', color: '#64748B', marginBottom: '4px', fontWeight: 600 }}>
                  Filter Matrix ({weightsMatrix.length}×{weightsMatrix[0]?.length})
                </div>
                <div style={{
                  display: 'grid',
                  gridTemplateColumns: `repeat(${weightsMatrix[0]?.length || 4}, 14px)`,
                  gap: '1px',
                  padding: '2px',
                  background: '#F8FAFC',
                  borderRadius: '3px',
                  border: '1px solid #E2E8F0',
                  maxHeight: '100px',
                  overflowY: 'auto',
                }}>
                  {weightsMatrix.map((row, rIdx) =>
                    row.map((val, cIdx) => {
                      const chIdx = Math.floor(cIdx / (kH * kW))
                      return (
                        <div
                          key={`${rIdx}-${cIdx}`}
                          style={{
                            width: '14px',
                            height: '14px',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            background: chIdx === 0 ? '#FEE2E2' : chIdx === 1 ? '#DCFCE7' : '#DBEAFE',
                            border: chIdx === 0 ? '1px solid #F87171' : chIdx === 1 ? '1px solid #10B981' : '1px solid #3B82F6',
                            borderRadius: '1px',
                            fontSize: '6px',
                            fontWeight: 600,
                            color: '#3730A3',
                          }}
                          title={`Row ${rIdx} (OutCh${rIdx}), Col ${cIdx} (Ch${chIdx})`}
                        >
                          {val.toFixed(1)}
                        </div>
                      )
                    })
                  )}
                </div>
                <div style={{ fontSize: '7px', color: '#94A3B8', marginTop: '2px' }}>
                  {weightsMatrix.length} output channels × {weightsMatrix[0]?.length} weights each
                </div>
              </div>
            </div>
          </div>

          {/* Step 3: Ready for Multiplication */}
          <div style={{
            fontSize: '8px',
            color: '#1E40AF',
            padding: '4px',
            background: '#EFF6FF',
            borderRadius: '3px',
            border: '1px solid #3B82F6',
          }}>
            ✓ Ready for NPU: Filter ({weightsMatrix.length}×{weightsMatrix[0]?.length}) × im2col ({im2colMatrix.length}×{im2colMatrix[0]?.length}) = Output ({weightsMatrix.length}×{im2colMatrix[0]?.length})
          </div>
        </>
      )}
    </div>
  )
}
