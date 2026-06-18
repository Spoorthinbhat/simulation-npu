import React from 'react'
import type { CycleSnapshot, PEState } from '../types/simulation'

interface Props {
  snapshot: CycleSnapshot | null
  selectedPE: PEState | null
  matrixA: number[][]
  matrixB: number[][]
}

export default function ComputationPanel({ snapshot, selectedPE, matrixA, matrixB }: Props) {
  if (!snapshot || !matrixA || !matrixB) {
    return (
      <div style={{ padding: '20px', textAlign: 'center', color: '#64748B', fontFamily: 'monospace', fontSize: '11px' }}>
        Run simulation to see computation details
      </div>
    )
  }

  const pe = selectedPE || snapshot.pe_states.find(p => p.active) || snapshot.pe_states[0]
  if (!pe) return null

  const [row, col] = pe.pe_id
  const kStep = snapshot.k_step ?? 0
  const aVal = matrixA[row]?.[kStep] ?? 0
  const bVal = matrixB[kStep]?.[col] ?? 0
  const product = aVal * bVal
  const accumulator = pe.accumulator

  const isComputePhase = snapshot.phase === 'compute'

  return (
    <div style={{ padding: '12px', background: '#FFFFFF' }}>
      <div style={{ fontSize: '11px', color: '#1E293B', fontFamily: 'monospace', fontWeight: 600, marginBottom: '12px' }}>
        Computation Details
      </div>

      {/* K-step indicator */}
      {snapshot.phase === 'compute' && snapshot.k_step !== null && (
        <div style={{
          padding: '8px',
          background: '#F8FAFC',
          borderRadius: '4px',
          marginBottom: '12px',
          fontSize: '10px',
          fontFamily: 'monospace',
          color: '#64748B',
          textAlign: 'center',
          border: '1px solid #E2E8F0',
        }}>
          <div style={{ fontWeight: 600, color: '#1E293B', marginBottom: '4px' }}>
            K-Step: {snapshot.k_step} / {matrixA[0]?.length || 0}
          </div>
          <div style={{ color: '#64748B' }}>
            All {snapshot.active_pe_count} PEs computing simultaneously
          </div>
        </div>
      )}

      {/* PE Info */}
      <div style={{
        padding: '8px',
        background: '#F8FAFC',
        borderRadius: '4px',
        marginBottom: '12px',
        fontSize: '10px',
        fontFamily: 'monospace',
        color: '#64748B',
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
          <span>PE:</span>
          <span style={{ color: '#1E293B', fontWeight: 600 }}>PE({row},{col})</span>
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
          <span>Computes:</span>
          <span style={{ color: '#1E293B' }}>C[{row}][{col}]</span>
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
          <span>Instruction:</span>
          <span style={{ color: pe.active ? '#10B981' : '#94A3B8', fontWeight: 600 }}>
            {pe.instruction}
          </span>
        </div>
      </div>

      {/* Computation */}
      {isComputePhase && pe.active ? (
        <div style={{
          padding: '12px',
          background: '#F8FAFC',
          borderRadius: '4px',
          marginBottom: '12px',
          border: '1px solid #E2E8F0',
        }}>
          <div style={{ fontSize: '10px', color: '#64748B', fontFamily: 'monospace', marginBottom: '8px' }}>
            Current Operation:
          </div>
          
          {/* Multiplication */}
          <div style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            padding: '8px',
            background: '#FFFFFF',
            borderRadius: '4px',
            marginBottom: '8px',
            fontSize: '12px',
            fontFamily: 'monospace',
          }}>
            <div style={{
              padding: '4px 8px',
              background: '#F97316',
              color: '#fff',
              borderRadius: '3px',
              fontWeight: 600,
            }}>
              A[{row}][{kStep}]
            </div>
            <span style={{ color: '#94A3B8' }}>×</span>
            <div style={{
              padding: '4px 8px',
              background: '#60A5FA',
              color: '#fff',
              borderRadius: '3px',
              fontWeight: 600,
            }}>
              B[{kStep}][{col}]
            </div>
            <span style={{ color: '#94A3B8' }}>=</span>
            <div style={{
              padding: '4px 8px',
              background: '#10B981',
              color: '#fff',
              borderRadius: '3px',
              fontWeight: 600,
            }}>
              {product.toFixed(2)}
            </div>
          </div>

          {/* Values */}
          <div style={{
            display: 'flex',
            justifyContent: 'space-between',
            padding: '6px',
            background: '#FFFFFF',
            borderRadius: '3px',
            fontSize: '10px',
            fontFamily: 'monospace',
            color: '#64748B',
          }}>
            <span>{aVal.toFixed(3)}</span>
            <span>×</span>
            <span>{bVal.toFixed(3)}</span>
            <span>=</span>
            <span style={{ color: '#10B981', fontWeight: 600 }}>{product.toFixed(3)}</span>
          </div>
        </div>
      ) : (
        <div style={{
          padding: '12px',
          background: '#F8FAFC',
          borderRadius: '4px',
          marginBottom: '12px',
          fontSize: '10px',
          fontFamily: 'monospace',
          color: '#94A3B8',
          textAlign: 'center',
        }}>
          {snapshot.phase === 'load' ? 'Loading data from DRAM...' :
           snapshot.phase === 'writeback' ? 'Writing results to SRAM...' :
           snapshot.phase === 'store' ? 'Storing output to DRAM...' :
           'Idle'}
        </div>
      )}

      {/* Accumulator */}
      <div style={{
        padding: '8px',
        background: '#F8FAFC',
        borderRadius: '4px',
        fontSize: '10px',
        fontFamily: 'monospace',
        color: '#64748B',
      }}>
        <div style={{ marginBottom: '4px' }}>Accumulator:</div>
        <div style={{
          fontSize: '14px',
          color: '#7C3AED',
          fontWeight: 600,
          padding: '4px',
          background: '#FFFFFF',
          borderRadius: '3px',
          textAlign: 'center',
        }}>
          {accumulator.toFixed(3)}
        </div>
        {isComputePhase && pe.active && (
          <div style={{
            marginTop: '4px',
            fontSize: '9px',
            color: '#94A3B8',
            textAlign: 'center',
          }}>
            {accumulator.toFixed(3)} + {product.toFixed(3)} = {(accumulator + product).toFixed(3)}
          </div>
        )}
      </div>

      {/* Fire Count */}
      <div style={{
        marginTop: '8px',
        fontSize: '9px',
        fontFamily: 'monospace',
        color: '#94A3B8',
        textAlign: 'center',
      }}>
        MAC operations: {pe.fire_count}
      </div>
    </div>
  )
}
