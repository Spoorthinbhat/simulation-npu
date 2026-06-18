import React from 'react'
import type { PEState, CycleSnapshot } from '../types/simulation'

interface Props {
  pe: PEState | null
  snapshot: CycleSnapshot | null
  onClose: () => void
}

function Row({ label, value, accent }: { label: string; value: string | number; accent?: boolean }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '3px 0', borderBottom: '1px solid #E2E8F0' }}>
      <span style={{ fontSize: '10px', color: '#64748B', fontFamily: 'monospace' }}>{label}</span>
      <span style={{ fontSize: '10px', color: accent ? '#059669' : '#1E293B', fontFamily: 'monospace', fontWeight: accent ? 600 : 400 }}>
        {typeof value === 'number' ? value.toFixed(6) : value}
      </span>
    </div>
  )
}

const DetailPanel: React.FC<Props> = ({ pe, snapshot, onClose }) => {
  if (!pe) {
    return (
      <div style={{ background: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: '8px', padding: '16px', minWidth: '220px' }}>
        <div style={{ fontSize: '11px', color: '#94A3B8', fontFamily: 'monospace', textAlign: 'center', marginTop: '20px' }}>
          Click a PE cell to inspect
        </div>
      </div>
    )
  }

  const stateColor = pe.active ? '#10B981' : pe.stall ? '#F59E0B' : '#94A3B8'

  return (
    <div style={{ background: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: '8px', padding: '12px', minWidth: '220px', maxWidth: '260px' }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
        <div>
          <span style={{ fontSize: '13px', color: '#1E293B', fontFamily: 'monospace', fontWeight: 700 }}>
            PE [{pe.pe_id[0]},{pe.pe_id[1]}]
          </span>
          <span style={{
            marginLeft: '8px', fontSize: '9px', fontFamily: 'monospace',
            padding: '2px 6px', borderRadius: '10px',
            backgroundColor: stateColor + '22', border: `1px solid ${stateColor}`, color: stateColor
          }}>
            {pe.instruction}
          </span>
        </div>
        <button
          onClick={onClose}
          style={{ background: 'none', border: 'none', color: '#94A3B8', cursor: 'pointer', fontSize: '14px', padding: '0 4px' }}
        >✕</button>
      </div>

      {/* Accumulator highlight */}
      <div style={{
        background: '#F8FAFC', border: '1px solid #E2E8F0', borderRadius: '6px',
        padding: '8px 10px', marginBottom: '10px', textAlign: 'center'
      }}>
        <div style={{ fontSize: '9px', color: '#64748B', fontFamily: 'monospace', marginBottom: '2px' }}>ACCUMULATOR</div>
        <div style={{ fontSize: '16px', color: '#059669', fontFamily: 'monospace', fontWeight: 700 }}>
          {pe.accumulator.toFixed(6)}
        </div>
        <div style={{ fontSize: '9px', color: '#94A3B8', fontFamily: 'monospace', marginTop: '2px' }}>
          {pe.fire_count} MAC{pe.fire_count !== 1 ? 's' : ''} fired
        </div>
      </div>

      {/* Register file */}
      <div style={{ fontSize: '10px', color: '#64748B', fontFamily: 'monospace', marginBottom: '4px', letterSpacing: '0.05em' }}>
        REGISTER FILE
      </div>
      <div style={{ background: '#F8FAFC', borderRadius: '4px', padding: '6px 8px', marginBottom: '10px' }}>
        <Row label="reg_a (activation)" value={pe.reg_a ?? '—'} accent={pe.input_ready_a} />
        <Row label="reg_b (weight)" value={pe.reg_b ?? '—'} accent={pe.input_ready_b} />
        <Row label="input_ready_a" value={pe.input_ready_a ? 'true' : 'false'} />
        <Row label="input_ready_b" value={pe.input_ready_b ? 'true' : 'false'} />
      </div>

      {/* Status */}
      <div style={{ fontSize: '10px', color: '#64748B', fontFamily: 'monospace', marginBottom: '4px', letterSpacing: '0.05em' }}>
        STATUS
      </div>
      <div style={{ background: '#F8FAFC', borderRadius: '4px', padding: '6px 8px', marginBottom: '10px' }}>
        <Row label="active" value={pe.active ? 'true' : 'false'} />
        <Row label="stall" value={pe.stall ? 'true' : 'false'} />
        <Row label="local cycle" value={pe.cycle} />
      </div>

      {/* MAC equation */}
      {pe.active && pe.reg_a !== null && pe.reg_b !== null && (
        <div style={{ background: '#ECFDF5', border: '1px solid #6EE7B7', borderRadius: '6px', padding: '8px 10px' }}>
          <div style={{ fontSize: '9px', color: '#059669', fontFamily: 'monospace', marginBottom: '4px' }}>CURRENT MAC</div>
          <div style={{ fontSize: '11px', color: '#059669', fontFamily: 'monospace' }}>
            acc += {pe.reg_a.toFixed(4)} × {pe.reg_b.toFixed(4)}
          </div>
          <div style={{ fontSize: '11px', color: '#10B981', fontFamily: 'monospace', marginTop: '2px' }}>
            acc = {pe.accumulator.toFixed(4)}
          </div>
        </div>
      )}

      {/* Snapshot stats */}
      {snapshot && (
        <div style={{ marginTop: '10px', fontSize: '9px', color: '#94A3B8', fontFamily: 'monospace' }}>
          Cycle {snapshot.cycle} · {snapshot.active_pe_count} active · {snapshot.stall_pe_count} stalled
        </div>
      )}
    </div>
  )
}

export default DetailPanel
