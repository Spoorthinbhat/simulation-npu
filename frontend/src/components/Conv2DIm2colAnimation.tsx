import React, { useState, useEffect } from 'react'

interface Props {
  im2colMatrix?: number[][]
  onComplete?: () => void
  onAnimationComplete?: () => void
  isReplaying?: boolean
}

export default function Conv2DIm2colAnimation({ im2colMatrix, onComplete, onAnimationComplete, isReplaying = false }: Props) {
  const [step, setStep] = useState(0)
  const [windowPosition, setWindowPosition] = useState<[number, number]>([0, 0])
  const [builtColumns, setBuiltColumns] = useState<number[]>([])
  const [isPlaying, setIsPlaying] = useState(true)
  const [caption, setCaption] = useState("Step 1: CPU Preprocessing (im2col)")

  // Reset animation when isReplaying changes
  useEffect(() => {
    if (isReplaying) {
      setStep(0)
      setWindowPosition([0, 0])
      setBuiltColumns([])
      setIsPlaying(true)
      setCaption("Step 1: CPU Preprocessing (im2col)")
    }
  }, [isReplaying])

  // Input data
  const input = [
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    [[10, 11, 12], [13, 14, 15], [16, 17, 18]],
    [[19, 20, 21], [22, 23, 24], [25, 26, 27]],
  ]

  const [C_in, H, W] = [3, 3, 3]
  const [kH, kW] = [2, 2]
  const stride = 1
  const positions: [number, number][] = [[0, 0], [0, 1], [1, 0], [1, 1]]

  useEffect(() => {
    if (!isPlaying) return

    const interval = setInterval(() => {
      setStep((prev) => {
        if (prev >= positions.length) {
          setIsPlaying(false)
          onComplete?.()
          onAnimationComplete?.()
          return prev
        }
        return prev + 1
      })
    }, 2000)

    return () => clearInterval(interval)
  }, [isPlaying, positions.length, onComplete, onAnimationComplete])

  // Update caption based on step
  useEffect(() => {
    if (step === 0) {
      setCaption("Step 1: CPU Preprocessing (im2col)")
    } else if (step <= positions.length) {
      const subStep = (step - 1) % 3
      if (subStep === 0) setCaption("Extract patch")
      else if (subStep === 1) setCaption("Flatten to column")
      else setCaption("Append to im2col matrix")
    } else {
      setCaption("CPU preprocessing complete")
    }
  }, [step, positions.length])

  useEffect(() => {
    if (step > 0 && step <= positions.length) {
      const pos = positions[step - 1]
      setWindowPosition(pos)
      
      // Build column for this position
      const column: number[] = []
      for (let ch = 0; ch < C_in; ch++) {
        for (let r = 0; r < kH; r++) {
          for (let c = 0; c < kW; c++) {
            column.push(input[ch][pos[0] + r][pos[1] + c])
          }
        }
      }
      setBuiltColumns((prev) => [...prev, ...column])
    }
  }, [step])

  const getCurrentPatch = () => {
    const [r, c] = windowPosition
    const patch: number[][][] = []
    for (let ch = 0; ch < C_in; ch++) {
      const channelPatch: number[][] = []
      for (let i = 0; i < kH; i++) {
        channelPatch.push(input[ch][r + i].slice(c, c + kW))
      }
      patch.push(channelPatch)
    }
    return patch
  }

  const getCurrentColumn = () => {
    const patch = getCurrentPatch()
    const column: number[] = []
    for (let ch = 0; ch < C_in; ch++) {
      for (let r = 0; r < kH; r++) {
        for (let c = 0; c < kW; c++) {
          column.push(patch[ch][r][c])
        }
      }
    }
    return column
  }

  const isCellInWindow = (ch: number, r: number, c: number) => {
    const [wr, wc] = windowPosition
    return r >= wr && r < wr + kH && c >= wc && c < wc + kW
  }

  return (
    <div style={{
      padding: '16px',
      background: '#FFFFFF',
      borderRadius: '8px',
      border: '1px solid #E2E8F0',
      fontFamily: 'Inter, sans-serif',
    }}>
      <div style={{ fontSize: '12px', fontWeight: 600, color: '#1E293B', marginBottom: '12px' }}>
        CNN Preprocessing: im2col on CPU
      </div>

      {/* Caption */}
      <div style={{
        fontSize: '10px',
        color: '#64748B',
        marginBottom: '16px',
        padding: '8px',
        background: '#F8FAFC',
        borderRadius: '4px',
        border: '1px solid #E2E8F0',
      }}>
        <div style={{ fontSize: '9px', fontWeight: 600, color: '#1E293B', marginBottom: '4px' }}>
          {caption}
        </div>
        {step === 0 && (
          <div style={{ fontSize: '8px', color: '#94A3B8' }}>
            Preparing data for efficient matrix multiplication
          </div>
        )}
      </div>

      {/* Main visualization */}
      <div style={{ display: 'flex', gap: '24px', alignItems: 'flex-start', flexWrap: 'wrap' }}>
        {/* Input Tensor with Sliding Window */}
        <div>
          <div style={{ fontSize: '9px', fontWeight: 600, color: '#64748B', marginBottom: '8px' }}>
            Input Tensor (3×3×3)
          </div>
          <div style={{ display: 'flex', gap: '8px' }}>
            {input.map((channel, chIdx) => (
              <div key={chIdx}>
                <div style={{ fontSize: '8px', color: '#64748B', marginBottom: '4px', fontWeight: 600 }}>
                  Channel {chIdx}
                </div>
                <div style={{
                  display: 'grid',
                  gridTemplateColumns: `repeat(${W}, 32px)`,
                  gap: '2px',
                  padding: '4px',
                  background: chIdx === 0 ? '#FEE2E2' : chIdx === 1 ? '#DCFCE7' : '#DBEAFE',
                  borderRadius: '4px',
                  border: `1px solid ${chIdx === 0 ? '#F87171' : chIdx === 1 ? '#10B981' : '#3B82F6'}`,
                }}>
                  {channel.map((row, rIdx) =>
                    row.map((val, cIdx) => (
                      <div
                        key={`${rIdx}-${cIdx}`}
                        style={{
                          width: '32px',
                          height: '32px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          background: isCellInWindow(chIdx, rIdx, cIdx) ? '#FEF3C7' : '#FFFFFF',
                          border: isCellInWindow(chIdx, rIdx, cIdx) ? '2px solid #F59E0B' : '1px solid #D1D5DB',
                          borderRadius: '2px',
                          fontSize: '9px',
                          fontWeight: isCellInWindow(chIdx, rIdx, cIdx) ? 700 : 600,
                          color: '#3730A3',
                          transition: 'all 0.3s ease',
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
          <div style={{ fontSize: '8px', color: '#94A3B8', marginTop: '4px' }}>
            2×2 window at position ({windowPosition[0]}, {windowPosition[1]})
          </div>
        </div>

        {/* Arrow */}
        {step > 0 && step <= positions.length && (
          <div style={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            minWidth: '60px',
            padding: '20px 0',
          }}>
            <div style={{ fontSize: '24px', color: '#64748B' }}>→</div>
            <div style={{ fontSize: '8px', color: '#94A3B8', marginTop: '4px' }}>
              flatten
            </div>
          </div>
        )}

        {/* Current Column Vector */}
        {step > 0 && step <= positions.length && (
          <div>
            <div style={{ fontSize: '9px', fontWeight: 600, color: '#64748B', marginBottom: '8px' }}>
              Column Vector (12×1)
            </div>
            <div style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(1, 32px)',
              gap: '1px',
              padding: '4px',
              background: '#F8FAFC',
              borderRadius: '4px',
              border: '1px solid #E2E8F0',
            }}>
              {getCurrentColumn().map((val, idx) => {
                const chIdx = Math.floor(idx / 4)
                return (
                  <div
                    key={idx}
                    style={{
                      width: '32px',
                      height: '20px',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      background: chIdx === 0 ? '#FEE2E2' : chIdx === 1 ? '#DCFCE7' : '#DBEAFE',
                      border: chIdx === 0 ? '1px solid #F87171' : chIdx === 1 ? '1px solid #10B981' : '1px solid #3B82F6',
                      borderRadius: '1px',
                      fontSize: '8px',
                      fontWeight: 600,
                      color: '#3730A3',
                      animation: 'fadeIn 0.3s ease',
                    }}
                  >
                    {val}
                  </div>
                )
              })}
            </div>
            <div style={{ fontSize: '8px', color: '#94A3B8', marginTop: '4px' }}>
              Ch0: rows 0-3 | Ch1: rows 4-7 | Ch2: rows 8-11
            </div>
          </div>
        )}

        {/* Arrow to Matrix */}
        {step > 0 && step <= positions.length && (
          <div style={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            minWidth: '60px',
            padding: '20px 0',
          }}>
            <div style={{ fontSize: '24px', color: '#64748B' }}>→</div>
            <div style={{ fontSize: '8px', color: '#94A3B8', marginTop: '4px' }}>
              append
            </div>
          </div>
        )}

        {/* im2col Matrix */}
        <div>
          <div style={{ fontSize: '9px', fontWeight: 600, color: '#64748B', marginBottom: '8px' }}>
            im2col Matrix (12×4)
          </div>
          <div style={{
            display: 'grid',
            gridTemplateColumns: `repeat(4, 24px)`,
            gap: '1px',
            padding: '4px',
            background: '#F8FAFC',
            borderRadius: '4px',
            border: '1px solid #E2E8F0',
          }}>
            {Array(12).fill(0).map((_, rIdx) =>
              Array(4).fill(0).map((_, cIdx) => {
                const chIdx = Math.floor(rIdx / 4)
                const value = builtColumns[rIdx * 4 + cIdx]
                const isFilled = value !== undefined
                return (
                  <div
                    key={`${rIdx}-${cIdx}`}
                    style={{
                      width: '24px',
                      height: '18px',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      background: isFilled ? (chIdx === 0 ? '#FEE2E2' : chIdx === 1 ? '#DCFCE7' : '#DBEAFE') : '#FFFFFF',
                      border: isFilled ? (chIdx === 0 ? '1px solid #F87171' : chIdx === 1 ? '1px solid #10B981' : '1px solid #3B82F6') : '1px solid #E2E8F0',
                      borderRadius: '1px',
                      fontSize: '7px',
                      fontWeight: 600,
                      color: isFilled ? '#3730A3' : '#94A3B8',
                      opacity: isFilled ? 1 : 0.3,
                      transition: 'all 0.3s ease',
                    }}
                  >
                    {isFilled ? value : ''}
                  </div>
                )
              })
            )}
          </div>
          <div style={{ fontSize: '8px', color: '#94A3B8', marginTop: '4px' }}>
            Rows 0-3: Ch0 | Rows 4-7: Ch1 | Rows 8-11: Ch2
          </div>
        </div>
      </div>

      {/* Progress indicator */}
      <div style={{
        marginTop: '16px',
        padding: '8px',
        background: '#F8FAFC',
        borderRadius: '4px',
        border: '1px solid #E2E8F0',
      }}>
        <div style={{ fontSize: '8px', color: '#64748B', marginBottom: '4px' }}>
          Progress: {Math.min(step, positions.length)} / {positions.length} positions
        </div>
        <div style={{
          height: '4px',
          background: '#E2E8F0',
          borderRadius: '2px',
          overflow: 'hidden',
        }}>
          <div style={{
            height: '100%',
            background: '#3B82F6',
            width: `${(Math.min(step, positions.length) / positions.length) * 100}%`,
            transition: 'width 0.3s ease',
          }} />
        </div>
      </div>

      {/* Completion message */}
      {step > positions.length && (
        <div style={{
          marginTop: '16px',
          padding: '12px',
          background: '#F0FDF4',
          borderRadius: '4px',
          border: '1px solid #10B981',
          animation: 'fadeIn 0.5s ease',
        }}>
          <div style={{ fontSize: '10px', fontWeight: 600, color: '#065F46', marginBottom: '4px' }}>
            👉 CPU preprocessing complete
          </div>
          <div style={{ fontSize: '9px', color: '#065F46', marginBottom: '4px' }}>
            👉 Data formatted for matrix multiplication
          </div>
          <div style={{ fontSize: '9px', color: '#065F46', fontWeight: 600 }}>
            👉 Press Play to start NPU processing pipeline
          </div>
        </div>
      )}

      {/* Control buttons */}
      <div style={{ marginTop: '12px', display: 'flex', gap: '8px' }}>
        <button
          onClick={() => setIsPlaying(!isPlaying)}
          style={{
            padding: '6px 12px',
            background: '#3B82F6',
            color: '#FFFFFF',
            border: 'none',
            borderRadius: '4px',
            fontSize: '9px',
            cursor: 'pointer',
          }}
        >
          {isPlaying ? '⏸ Pause' : '▶ Play'}
        </button>
        <button
          onClick={() => {
            setStep(0)
            setWindowPosition([0, 0])
            setBuiltColumns([])
            setIsPlaying(true)
          }}
          style={{
            padding: '6px 12px',
            background: '#64748B',
            color: '#FFFFFF',
            border: 'none',
            borderRadius: '4px',
            fontSize: '9px',
            cursor: 'pointer',
          }}
        >
          ↺ Restart
        </button>
      </div>

      <style>{`
        @keyframes fadeIn {
          from { opacity: 0; transform: translateY(-4px); }
          to { opacity: 1; transform: translateY(0); }
        }
      `}</style>
    </div>
  )
}
