import React from 'react'
import type { BufferSnapshot } from '../types/simulation'

interface Props {
  buffers: Record<string, BufferSnapshot>
  dmaActive: boolean
  dmaProgress: number
}

function matrixColor(v: number, min: number, max: number): string {
  if (max === min) return '#1E293B'
  const t = (v - min) / (max - min)
  const r = Math.round(16 + t * (139 - 16))
  const g = Math.round(185 + t * (50 - 185))
  const b = Math.round(129 + t * (19 - 129))
  return `rgb(${r},${g},${b})`
}

function MatrixHeatmap({ data, name }: { data: number[][]; name: string }) {
  if (!data || data.length === 0) return null
  const flat = data.flat()
  const min = Math.min(...flat)
  const max = Math.max(...flat)
  const rows = data.length
  const cols = data[0]?.length ?? 0
  const cellSz = Math.min(22, Math.floor(160 / Math.max(rows, cols)))

  return (
    <div>
      <div style={{ fontSize: '10px', color: '#64748B', fontFamily: 'monospace', marginBottom: '4px' }}>
        {name}  <span style={{ color: '#475569' }}>{rows}×{cols}</span>
      </div>
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: `repeat(${cols}, ${cellSz}px)`,
          gap: '1px',
          border: '1px solid #334155',
          borderRadius: '4px',
          overflow: 'hidden',
          width: 'fit-content',
        }}
      >
        {data.map((row, r) =>
          row.map((val, c) => (
            <div
              key={`${r}-${c}`}
              title={`[${r},${c}] = ${val.toFixed(4)}`}
              style={{
                width: cellSz,
                height: cellSz,
                backgroundColor: matrixColor(val, min, max),
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              {cellSz >= 18 && (
                <span style={{ fontSize: '7px', color: 'rgba(255,255,255,0.7)', fontFamily: 'monospace' }}>
                  {Math.abs(val) < 10 ? val.toFixed(1) : val.toFixed(0)}
                </span>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  )
}

const MemoryPanel: React.FC<Props> = ({ buffers, dmaActive, dmaProgress }) => {
  const bufferEntries = Object.entries(buffers)

  return (
    <div
      style={{
        background: '#1E293B',
        border: '1px solid #334155',
        borderRadius: '8px',
        padding: '12px',
        display: 'flex',
        flexDirection: 'column',
        gap: '12px',
        minWidth: '200px',
      }}
    >
      <div style={{ fontSize: '11px', color: '#94A3B8', fontFamily: 'monospace', fontWeight: 600, letterSpacing: '0.05em' }}>
        SRAM BUFFERS
      </div>

      {/* DMA status */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', fontFamily: 'monospace' }}>
          <span style={{ color: dmaActive ? '#60A5FA' : '#475569' }}>
            {dmaActive ? '⬤ DMA ACTIVE' : '○ DMA IDLE'}
          </span>
          <span style={{ color: '#64748B' }}>{Math.round(dmaProgress * 100)}%</span>
        </div>
        <div style={{ height: '4px', background: '#1E3A5F', borderRadius: '2px', overflow: 'hidden' }}>
          <div
            style={{
              height: '100%',
              width: `${dmaProgress * 100}%`,
              backgroundColor: dmaActive ? '#3B82F6' : '#10B981',
              borderRadius: '2px',
              transition: 'width 0.2s ease',
            }}
          />
        </div>
      </div>

      {/* Buffer heatmaps */}
      {bufferEntries.length === 0 ? (
        <div style={{ fontSize: '10px', color: '#475569', fontFamily: 'monospace', textAlign: 'center', padding: '20px 0' }}>
          No data in SRAM yet
        </div>
      ) : (
        bufferEntries.map(([name, buf]) => (
          <div key={name} style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <MatrixHeatmap data={buf.data} name={name.toUpperCase()} />
            <div style={{ fontSize: '9px', color: '#475569', fontFamily: 'monospace' }}>
              {buf.occupied_bytes} B  utilization {(buf.utilization * 100).toFixed(1)}%
            </div>
          </div>
        ))
      )}

      {/* Global SRAM util bar */}
      {bufferEntries.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '9px', color: '#475569', fontFamily: 'monospace' }}>
            <span>SRAM Total</span>
            <span>256 KB</span>
          </div>
          <div style={{ height: '3px', background: '#334155', borderRadius: '2px', overflow: 'hidden' }}>
            <div
              style={{
                height: '100%',
                width: `${(bufferEntries.reduce((acc, [, b]) => acc + b.occupied_bytes, 0) / (256 * 1024)) * 100}%`,
                backgroundColor: '#8B5CF6',
                borderRadius: '2px',
              }}
            />
          </div>
        </div>
      )}
    </div>
  )
}

export default MemoryPanel
