import React from 'react'
import type { PEState } from '../types/simulation'
import type { ViewMode } from '../store/simulationStore'

interface Props {
  pe: PEState
  selected: boolean
  viewMode: ViewMode
  onClick: () => void
  attentionPhase?: string
}

function getPEColor(pe: PEState, attentionPhase?: string): { bg: string; border: string; glow: string } {
  if (pe.instruction === 'STORE') {
    return { bg: '#E9D5FF', border: '#8B5CF6', glow: 'rgba(139,92,246,0.4)' }
  }
  if (pe.instruction === 'RESET') {
    return { bg: '#E2E8F0', border: '#94A3B8', glow: 'transparent' }
  }
  if (pe.active && pe.instruction === 'MAC') {
    // Phase C (SV) - highlight with different color to show attention weights × V multiplication
    if (attentionPhase === 'SV') {
      return { bg: '#DBEAFE', border: '#3B82F6', glow: 'rgba(59,130,246,0.6)' }
    }
    return { bg: '#D1FAE5', border: '#10B981', glow: 'rgba(16,185,129,0.4)' }
  }
  if (pe.stall) {
    return { bg: '#FEF3C7', border: '#F59E0B', glow: 'rgba(245,158,11,0.3)' }
  }
  return { bg: '#F8FAFC', border: '#E2E8F0', glow: 'transparent' }
}

const PECell: React.FC<Props> = ({ pe, selected, viewMode, onClick, attentionPhase }) => {
  const { bg, border, glow } = getPEColor(pe, attentionPhase)
  const hasAccum = pe.accumulator !== 0 || pe.fire_count > 0

  return (
    <div
      onClick={onClick}
      title={`PE[${pe.pe_id[0]},${pe.pe_id[1]}] | ${pe.instruction} | reg_a=${pe.reg_a?.toFixed(4) ?? 'null'} | reg_b=${pe.reg_b?.toFixed(4) ?? 'null'} | acc=${pe.accumulator.toFixed(4)}`}
      style={{
        backgroundColor: bg,
        border: `1.5px solid ${selected ? '#60A5FA' : border}`,
        boxShadow: selected
          ? '0 0 0 2px #60A5FA, 0 0 12px rgba(96,165,250,0.6)'
          : pe.active
          ? `0 0 8px ${glow}`
          : 'none',
        transition: 'all 0.15s ease',
        cursor: 'pointer',
        borderRadius: '4px',
        padding: '3px',
        minWidth: 0,
        userSelect: 'none',
        position: 'relative',
        overflow: 'hidden',
      }}
    >
      {/* Active pulse overlay */}
      {pe.active && pe.instruction === 'MAC' && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            background: 'rgba(16,185,129,0.08)',
            borderRadius: '3px',
          }}
        />
      )}

      {/* PE ID */}
      <div
        style={{
          fontSize: '8px',
          color: '#64748B',
          fontFamily: 'monospace',
          lineHeight: 1,
          marginBottom: '1px',
        }}
      >
        [{pe.pe_id[0]},{pe.pe_id[1]}]
      </div>

      {/* Accumulator value */}
      {(viewMode === 'advanced' || viewMode === 'intermediate') && (
        <div
          style={{
            fontSize: '9px',
            fontFamily: 'monospace',
            color: hasAccum ? '#059669' : '#94A3B8',
            fontWeight: hasAccum ? 600 : 400,
            lineHeight: 1.2,
            whiteSpace: 'nowrap',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
          }}
        >
          {pe.accumulator.toFixed(viewMode === 'advanced' ? 3 : 1)}
        </div>
      )}

      {/* Instruction badge */}
      {viewMode === 'advanced' && (
        <div
          style={{
            fontSize: '7px',
            fontFamily: 'monospace',
            color: pe.active ? '#059669' : pe.stall ? '#D97706' : '#94A3B8',
            lineHeight: 1,
            marginTop: '1px',
          }}
        >
          {pe.instruction}
        </div>
      )}

      {/* reg_a / reg_b mini display in advanced mode */}
      {viewMode === 'advanced' && pe.active && (
        <div style={{ fontSize: '7px', color: '#64748B', marginTop: '1px', fontFamily: 'monospace' }}>
          a={pe.reg_a?.toFixed(2)} b={pe.reg_b?.toFixed(2)}
        </div>
      )}

      {/* Beginner: just color dot */}
      {viewMode === 'beginner' && (
        <div
          style={{
            width: '8px',
            height: '8px',
            borderRadius: '50%',
            backgroundColor: pe.active ? '#10B981' : pe.stall ? '#F59E0B' : '#CBD5E1',
            margin: '2px auto',
          }}
        />
      )}
    </div>
  )
}

export default PECell
