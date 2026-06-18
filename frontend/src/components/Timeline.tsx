import React, { useEffect, useRef } from 'react'
import type { CycleSnapshot } from '../types/simulation'

interface Props {
  trace: CycleSnapshot[]
  currentCycle: number
  playing: boolean
  playSpeed: number
  onCycleChange: (c: number) => void
  onPlay: () => void
  onPause: () => void
  onStepForward: () => void
  onStepBack: () => void
  onSpeedChange: (s: number) => void
  onReset: () => void
  cpuAnimationRunning?: boolean
  speedLocked?: boolean
}

const PHASE_COLOR: Record<string, string> = {
  dma_load: '#3B82F6',
  compute: '#10B981',
  writeback: '#8B5CF6',
  dma_out: '#6366F1',
  softmax: '#F59E0B',
  idle: '#374151',
}

const Timeline: React.FC<Props> = ({
  trace,
  currentCycle,
  playing,
  playSpeed,
  onCycleChange,
  onPlay,
  onPause,
  onStepForward,
  onStepBack,
  onSpeedChange,
  onReset,
  cpuAnimationRunning = false,
  speedLocked = false,
}) => {
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)

  useEffect(() => {
    // When speed is locked (voice mode), advancement is driven externally
    // by narration completion, so skip the timer-based auto-advance.
    if (playing && trace.length > 0 && !speedLocked) {
      intervalRef.current = setInterval(() => {
        const { currentCycle: cur } = { currentCycle }
        if (currentCycle >= trace.length - 1) {
          onPause()
        } else {
          onStepForward()
        }
      }, Math.round(1000 / playSpeed))
    }
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current)
    }
  }, [playing, playSpeed, currentCycle, trace.length, speedLocked])

  const current = trace[currentCycle]
  const totalCycles = trace.length

  const phaseMinimap = trace.map((s) => PHASE_COLOR[s.phase] ?? '#374151')

  return (
    <div
      style={{
        background: '#FFFFFF',
        border: '1px solid #E2E8F0',
        borderRadius: '8px',
        padding: '12px 16px',
        display: 'flex',
        flexDirection: 'column',
        gap: '10px',
      }}
    >
      {/* Phase minimap */}
      <div style={{ display: 'flex', gap: '1px', height: '6px', borderRadius: '3px', overflow: 'hidden' }}>
        {phaseMinimap.map((color, i) => (
          <div
            key={i}
            onClick={() => onCycleChange(i)}
            style={{
              flex: 1,
              backgroundColor: i === currentCycle ? '#FFFFFF' : color,
              cursor: 'pointer',
              transition: 'opacity 0.1s',
              opacity: i === currentCycle ? 1 : 0.7,
            }}
            title={`Cycle ${i}: ${trace[i]?.phase}`}
          />
        ))}
      </div>

      {/* Scrubber */}
      <input
        type="range"
        min={0}
        max={Math.max(0, totalCycles - 1)}
        value={currentCycle}
        onChange={(e) => onCycleChange(Number(e.target.value))}
        style={{ width: '100%', accentColor: '#10B981', cursor: 'pointer' }}
      />

      {/* Controls row */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
        {/* Playback buttons */}
        <button onClick={onReset} title="Reset to cycle 0" style={btnStyle('#94A3B8')}>⏮</button>
        <button onClick={onStepBack} disabled={currentCycle === 0 || cpuAnimationRunning} title="Step back" style={btnStyle('#94A3B8')}>◀</button>
        <button
          onClick={playing ? onPause : onPlay}
          disabled={totalCycles === 0 || cpuAnimationRunning}
          style={btnStyle(playing ? '#059669' : cpuAnimationRunning ? '#1E3A5F' : '#10B981')}
          title={cpuAnimationRunning ? 'CPU Preprocessing Running...' : playing ? 'Pause' : 'Play'}
        >
          {cpuAnimationRunning ? '🔒' : playing ? '⏸' : '▶'}
        </button>
        <button onClick={onStepForward} disabled={currentCycle >= totalCycles - 1 || cpuAnimationRunning} title="Step forward" style={btnStyle('#94A3B8')}>▶</button>

        {/* Cycle counter */}
        <span style={{ fontFamily: 'monospace', fontSize: '13px', color: '#64748B', marginLeft: '8px' }}>
          Cycle{' '}
          <span style={{ color: '#1E293B', fontWeight: 600 }}>{currentCycle}</span>
          {' '}/ {Math.max(0, totalCycles - 1)}
        </span>

        {/* Speed control */}
        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: '6px' }}>
          {speedLocked ? (
            <span
              title="Speed is controlled by voice narration. Each cycle advances when its explanation finishes. Turn off voice to change speed."
              style={{
                fontSize: '11px', color: '#0369A1', fontFamily: 'monospace',
                background: '#F0F9FF', border: '1px solid #BAE6FD', borderRadius: 4,
                padding: '3px 8px', display: 'flex', alignItems: 'center', gap: 4,
              }}
            >
              🔊 Voice-paced (speed locked)
            </span>
          ) : (
            <>
              <span style={{ fontSize: '11px', color: '#64748B', fontFamily: 'monospace' }}>Speed</span>
              {[0.05, 0.1, 0.25, 0.5, 1, 2].map((s) => (
                <button
                  key={s}
                  onClick={() => onSpeedChange(s)}
                  style={{
                    ...btnStyle(playSpeed === s ? '#1D4ED8' : '#E2E8F0'),
                    fontSize: '10px',
                    padding: '3px 6px',
                  }}
                >
                  {s}×
                </button>
              ))}
            </>
          )}
        </div>
      </div>

      {/* Phase + description */}
      {current && (
        <div style={{ display: 'flex', gap: '8px', alignItems: 'flex-start' }}>
          <span
            style={{
              fontSize: '10px',
              fontFamily: 'monospace',
              padding: '2px 6px',
              borderRadius: '4px',
              backgroundColor: PHASE_COLOR[current.phase] + '22',
              border: `1px solid ${PHASE_COLOR[current.phase]}`,
              color: PHASE_COLOR[current.phase],
              whiteSpace: 'nowrap',
              flexShrink: 0,
            }}
          >
            {current.phase.toUpperCase()}
          </span>
          <span style={{ fontSize: '11px', color: '#64748B', fontFamily: 'monospace', lineHeight: '1.4' }}>
            {current.description}
          </span>
        </div>
      )}
    </div>
  )
}

function btnStyle(bg: string): React.CSSProperties {
  return {
    backgroundColor: bg,
    border: '1px solid #E2E8F0',
    borderRadius: '4px',
    color: '#1E293B',
    padding: '4px 10px',
    cursor: 'pointer',
    fontSize: '13px',
    fontFamily: 'monospace',
  }
}

export default Timeline
