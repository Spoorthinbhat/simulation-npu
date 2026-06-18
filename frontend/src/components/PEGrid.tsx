import React, { useMemo } from 'react'
import type { CycleSnapshot, PEState, InterconnectFlow } from '../types/simulation'
import type { ViewMode } from '../store/simulationStore'
import PECell from './PECell'

interface Props {
  snapshot: CycleSnapshot | null
  selectedPE: [number, number] | null
  viewMode: ViewMode
  onSelectPE: (pe: [number, number] | null) => void
}

const GRID = 8

function FlowArrows({ flows, cellSize }: { flows: InterconnectFlow[]; cellSize: number }) {
  const GAP = 4
  const total = (cellSize + GAP) * GRID

  return (
    <svg
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: total,
        height: total,
        pointerEvents: 'none',
        zIndex: 10,
      }}
    >
      <defs>
        <marker id="arr-act" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">
          <path d="M0,0 L6,3 L0,6 Z" fill="#F97316" opacity="0.9" />
        </marker>
        <marker id="arr-wt" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">
          <path d="M0,0 L6,3 L0,6 Z" fill="#60A5FA" opacity="0.9" />
        </marker>
        <marker id="arr-ps" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">
          <path d="M0,0 L6,3 L0,6 Z" fill="#A78BFA" opacity="0.9" />
        </marker>
      </defs>
      {flows.slice(0, 64).map((f, idx) => {
        if (typeof f.dst === 'string') return null
        const dstRow = f.dst[0]
        const dstCol = f.dst[1]
        if (dstRow < 0 || dstRow >= GRID || dstCol < 0 || dstCol >= GRID) return null

        const cx = (c: number) => c * (cellSize + GAP) + cellSize / 2
        const cy = (r: number) => r * (cellSize + GAP) + cellSize / 2

        let x1: number, y1: number
        const x2 = cx(dstCol)
        const y2 = cy(dstRow)

        if (f.flow_type === 'activation') {
          x1 = dstCol === 0 ? -4 : cx(dstCol - 1)
          y1 = cy(dstRow)
        } else if (f.flow_type === 'weight') {
          x1 = cx(dstCol)
          y1 = dstRow === 0 ? -4 : cy(dstRow - 1)
        } else {
          return null
        }

        const color = f.flow_type === 'activation' ? '#F97316' : '#60A5FA'
        const marker = f.flow_type === 'activation' ? 'url(#arr-act)' : 'url(#arr-wt)'

        return (
          <line
            key={idx}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={color}
            strokeWidth="1.2"
            strokeOpacity="0.7"
            markerEnd={marker}
          />
        )
      })}
    </svg>
  )
}

const PEGrid: React.FC<Props> = ({ snapshot, selectedPE, viewMode, onSelectPE }) => {
  const CELL = viewMode === 'advanced' ? 78 : viewMode === 'intermediate' ? 64 : 52
  const GAP = 4

  const peMap = useMemo<Record<string, PEState>>(() => {
    if (!snapshot) return {}
    const m: Record<string, PEState> = {}
    snapshot.pe_states.forEach((p) => {
      m[`${p.pe_id[0]}-${p.pe_id[1]}`] = p
    })
    return m
  }, [snapshot])

  const flows = snapshot?.interconnect_flows ?? []
  const total = (CELL + GAP) * GRID

  return (
    <div style={{ position: 'relative', width: total, height: total, flexShrink: 0 }}>
      {/* SVG flow arrows */}
      {flows.length > 0 && viewMode !== 'beginner' && (
        <FlowArrows flows={flows} cellSize={CELL} />
      )}

      {/* PE grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: `repeat(${GRID}, ${CELL}px)`,
          gridTemplateRows: `repeat(${GRID}, ${CELL}px)`,
          gap: `${GAP}px`,
          position: 'relative',
        }}
      >
        {Array.from({ length: GRID }, (_, r) =>
          Array.from({ length: GRID }, (_, c) => {
            const key = `${r}-${c}`
            const pe: PEState = peMap[key] ?? {
              pe_id: [r, c],
              accumulator: 0,
              reg_a: null,
              reg_b: null,
              input_ready_a: false,
              input_ready_b: false,
              active: false,
              stall: false,
              instruction: 'IDLE',
              cycle: 0,
              fire_count: 0,
            }
            return (
              <PECell
                key={key}
                pe={pe}
                selected={selectedPE?.[0] === r && selectedPE?.[1] === c}
                viewMode={viewMode}
                attentionPhase={snapshot?.attention_phase}
                onClick={() =>
                  onSelectPE(
                    selectedPE?.[0] === r && selectedPE?.[1] === c ? null : [r, c]
                  )
                }
              />
            )
          })
        )}
      </div>

      {/* Legend */}
      <div
        style={{
          position: 'absolute',
          bottom: -28,
          left: 0,
          display: 'flex',
          gap: '12px',
          fontSize: '10px',
          color: '#64748B',
          fontFamily: 'monospace',
          whiteSpace: 'nowrap',
        }}
      >
        {[
          { color: '#10B981', label: 'MAC fire' },
          { color: '#F59E0B', label: 'Stall' },
          { color: '#7C3AED', label: 'Writeback' },
          { color: '#374151', label: 'Idle' },
        ].map(({ color, label }) => (
          <span key={label} style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <span style={{ width: 8, height: 8, backgroundColor: color, borderRadius: 2, display: 'inline-block' }} />
            {label}
          </span>
        ))}
        {viewMode !== 'beginner' && (
          <>
            <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
              <span style={{ width: 16, height: 2, backgroundColor: '#F97316', display: 'inline-block' }} />
              Activation
            </span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
              <span style={{ width: 16, height: 2, backgroundColor: '#60A5FA', display: 'inline-block' }} />
              Weight
            </span>
          </>
        )}
      </div>
    </div>
  )
}

export default PEGrid
