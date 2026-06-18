import React, { useMemo } from 'react'
import type { CycleSnapshot, PEState } from '../types/simulation'
import type { ViewMode } from '../store/simulationStore'
import PECell from './PECell'

interface Props {
  snapshot: CycleSnapshot | null
  selectedPE: [number, number] | null
  viewMode: ViewMode
  onSelectPE: (pe: [number, number] | null) => void
}

const GRID = 8
const CELL_SIZE = 48
const GAP = 6
const GRID_WIDTH = (CELL_SIZE + GAP) * GRID

export default function HierarchicalMemoryView({ snapshot, selectedPE, viewMode, onSelectPE }: Props) {
  if (!snapshot) {
    return (
      <div style={{ padding: '40px 20px', textAlign: 'center', color: '#64748B', fontFamily: 'monospace' }}>
        Select an operation and click ▶ Run Simulation
      </div>
    )
  }

  // Beginner mode: simplified view
  if (viewMode === 'beginner') {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '24px', padding: '20px', background: '#FFFFFF' }}>
        {/* Phase indicator */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '12px' }}>
          <div style={{
            padding: '4px 12px',
            background: snapshot.phase === 'load' ? '#3B82F6' : snapshot.phase === 'compute' ? '#10B981' : snapshot.phase === 'writeback' ? '#F59E0B' : '#8B5CF6',
            color: '#fff',
            borderRadius: '4px',
            fontSize: '11px',
            fontFamily: 'monospace',
            fontWeight: 600,
          }}>
            {snapshot.phase_name}
          </div>
          <span style={{ fontSize: '12px', color: '#64748B', fontFamily: 'monospace' }}>
            {snapshot.description}
          </span>
        </div>

        {/* Simple flow diagram */}
        <div style={{
          padding: '20px',
          background: '#F8FAFC',
          borderRadius: '8px',
          border: '1px solid #E2E8F0',
        }}>
          <div style={{ fontSize: '11px', color: '#64748B', fontFamily: 'monospace', fontWeight: 600, marginBottom: '16px', textAlign: 'center' }}>
            Data Flow
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '12px' }}>
            <div style={{
              padding: '8px 16px',
              background: '#F97316',
              color: '#fff',
              borderRadius: '6px',
              fontSize: '12px',
              fontFamily: 'monospace',
              fontWeight: 600,
            }}>
              DRAM (External Memory)
            </div>
            <div style={{ color: '#94A3B8', fontSize: '20px' }}>↓</div>
            <div style={{
              padding: '8px 16px',
              background: '#60A5FA',
              color: '#fff',
              borderRadius: '6px',
              fontSize: '12px',
              fontFamily: 'monospace',
              fontWeight: 600,
            }}>
              SRAM (On-Chip Buffer)
            </div>
            <div style={{ color: '#94A3B8', fontSize: '20px' }}>↓</div>
            <div style={{
              padding: '8px 16px',
              background: '#10B981',
              color: '#fff',
              borderRadius: '6px',
              fontSize: '12px',
              fontFamily: 'monospace',
              fontWeight: 600,
            }}>
              PE Array (Compute)
            </div>
          </div>
        </div>

        {/* Active operation */}
        <div style={{
          padding: '12px',
          background: '#F8FAFC',
          borderRadius: '6px',
          fontSize: '11px',
          color: '#64748B',
          fontFamily: 'monospace',
          textAlign: 'center',
        }}>
          {snapshot.phase === 'load' ? 'Loading data from external memory...' :
           snapshot.phase === 'compute' ? `Computing: ${snapshot.active_pe_count} PEs active` :
           snapshot.phase === 'writeback' ? 'Writing results to buffer...' :
           'Storing output to memory...'}
        </div>
      </div>
    )
  }

  // DRAM block - input data (A and B) always, output (C) only after store phase
  const dramBlocks = [
    { name: 'A', color: '#F97316' },
    { name: 'B', color: '#60A5FA' },
    ...(snapshot.phase === 'store' ? [{ name: 'C', color: '#A78BFA' }] : []),
  ]

  // SRAM state
  const sramTiles = snapshot.sram_state || {}
  // Use total_occupied from backend if available, otherwise calculate from tiles
  const sramOccupancy = Object.values(sramTiles).reduce((sum, tile) => sum + (tile.total_occupied || tile.occupancy || 0), 0)
  const sramTotal = 256 * 1024

  // PE grid
  const peStates = snapshot.pe_states || []

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px', padding: '20px', background: '#FFFFFF' }}>
      {/* Phase indicator */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '12px' }}>
        <div style={{
          padding: '4px 12px',
          background: snapshot.phase === 'load' ? '#3B82F6' : snapshot.phase === 'compute' ? '#10B981' : snapshot.phase === 'writeback' ? '#F59E0B' : '#8B5CF6',
          color: '#fff',
          borderRadius: '4px',
          fontSize: '11px',
          fontFamily: 'monospace',
          fontWeight: 600,
        }}>
          {snapshot.phase_name}
        </div>
        <span style={{ fontSize: '12px', color: '#64748B', fontFamily: 'monospace' }}>
          {snapshot.description}
        </span>
      </div>

      {/* DRAM Block */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <div style={{ fontSize: '11px', color: '#64748B', fontFamily: 'monospace', fontWeight: 600, letterSpacing: '0.05em' }}>
          DRAM (External Memory)
        </div>
        <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
          {dramBlocks.map((block) => (
            <div
              key={block.name}
              style={{
                width: '100px',
                height: '60px',
                background: block.color + '22',
                border: `2px solid ${block.color}`,
                borderRadius: '6px',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: '12px',
                fontFamily: 'monospace',
                fontWeight: 600,
                color: block.color,
              }}
            >
              {block.name}
            </div>
          ))}
        </div>
      </div>

      {/* DMA Transfer Indicator */}
      {snapshot.dma_active && snapshot.dma_transfers.length > 0 && (
        <div style={{
          padding: '12px',
          background: '#EFF6FF',
          border: '1px solid #3B82F6',
          borderRadius: '6px',
          fontSize: '11px',
          color: '#1E40AF',
          fontFamily: 'monospace',
        }}>
          <div style={{ fontWeight: 600, marginBottom: '8px' }}>DMA Transfers:</div>
          {snapshot.dma_transfers.map((t, i) => (
            <div key={i} style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              padding: '6px',
              background: '#FFFFFF',
              borderRadius: '4px',
              marginBottom: '4px',
            }}>
              <div style={{
                padding: '2px 6px',
                background: t.source === 'DRAM' ? '#F97316' : '#60A5FA',
                color: '#fff',
                borderRadius: '3px',
                fontSize: '9px',
                fontWeight: 600,
              }}>
                {t.source}
              </div>
              <span style={{ color: '#94A3B8' }}>→</span>
              <div style={{
                padding: '2px 6px',
                background: t.dest === 'SRAM' ? '#10B981' : '#A78BFA',
                color: '#fff',
                borderRadius: '3px',
                fontSize: '9px',
                fontWeight: 600,
              }}>
                {t.dest}
              </div>
              <span style={{ color: '#64748B', marginLeft: 'auto' }}>{t.label}</span>
            </div>
          ))}
          <div style={{ marginTop: '8px', background: '#FFFFFF', borderRadius: '3px', height: '4px', overflow: 'hidden' }}>
            <div style={{
              height: '100%',
              background: '#3B82F6',
              width: `${snapshot.dma_progress * 100}%`,
              transition: 'width 0.2s ease',
            }} />
          </div>
          <div style={{ marginTop: '4px', fontSize: '9px', color: '#64748B', textAlign: 'right' }}>
            {Math.round(snapshot.dma_progress * 100)}%
          </div>
        </div>
      )}

      {/* Mesh Routing Explanation */}
      {snapshot.phase === 'compute' && snapshot.k_step !== null && (
        <div style={{
          padding: '12px',
          background: '#F0FDF4',
          border: '1px solid #10B981',
          borderRadius: '6px',
          fontSize: '10px',
          color: '#065F46',
          fontFamily: 'monospace',
        }}>
          <div style={{ fontWeight: 600, marginBottom: '8px' }}>Mesh Network Routing:</div>
          <div style={{ marginBottom: '6px' }}>
            <strong>What is a mesh?</strong> Grid of PEs connected to neighbors (up, down, left, right)
          </div>
          <div style={{ marginBottom: '6px' }}>
            <strong>Data movement:</strong> Hop-by-hop through the mesh
          </div>
          <div style={{ marginBottom: '6px' }}>
            <strong>Current step k={snapshot.k_step}:</strong>
          </div>
          <div style={{ paddingLeft: '12px', marginBottom: '4px' }}>
            • Row {snapshot.k_step} of A moves horizontally across PEs
          </div>
          <div style={{ paddingLeft: '12px', marginBottom: '4px' }}>
            • Column {snapshot.k_step} of B moves vertically across PEs
          </div>
          <div style={{ paddingLeft: '12px' }}>
            • Each PE receives both values and multiplies them
          </div>
        </div>
      )}

      {/* Arrow down */}
      <div style={{ textAlign: 'center', color: '#94A3B8', fontSize: '16px' }}>↓</div>

      {/* SRAM Block */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <div style={{ fontSize: '11px', color: '#64748B', fontFamily: 'monospace', fontWeight: 600, letterSpacing: '0.05em' }}>
          SRAM (On-Chip Buffer) · {Math.round((sramOccupancy / sramTotal) * 100)}% occupied
        </div>
        <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
          {['A_tile', 'B_tile', 'output_tile'].map((name) => {
            const tile = sramTiles[name]
            // output_tile only active during writeback (PE→SRAM) and store (SRAM→DRAM)
            // A_tile and B_tile active during compute
            const isActive = (name === 'output_tile' && (snapshot.phase === 'writeback' || snapshot.phase === 'store')) ||
                            (name !== 'output_tile' && snapshot.phase === 'compute')
            return (
              <div
                key={name}
                style={{
                  width: '100px',
                  padding: '8px',
                  background: isActive ? '#ECFDF5' : '#F8FAFC',
                  border: `2px solid ${isActive ? '#10B981' : '#E2E8F0'}`,
                  borderRadius: '6px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '4px',
                  fontSize: '10px',
                  fontFamily: 'monospace',
                  color: isActive ? '#059669' : '#64748B',
                  boxShadow: isActive ? '0 0 8px #10B98133' : 'none',
                }}
              >
                <div style={{ fontWeight: 600 }}>{name}</div>
                {tile && <div>{tile.shape.join('×')}</div>}
                {tile && <div style={{ fontSize: '9px', color: '#94A3B8' }}>{tile.occupancy} B</div>}
              </div>
            )
          })}
        </div>
      </div>

      {/* Arrow down */}
      <div style={{ textAlign: 'center', color: '#94A3B8', fontSize: '16px' }}>↓</div>

      {/* PE Grid */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <div style={{ fontSize: '11px', color: '#64748B', fontFamily: 'monospace', fontWeight: 600, letterSpacing: '0.05em' }}>
          PE GRID (8×8) · {snapshot.active_pe_count} active · {snapshot.stall_pe_count} stalled
          {snapshot.phase === 'compute' && (
            <span style={{ color: '#9333EA', fontWeight: 600, marginLeft: '8px' }}>
              (Click PE to trace data)
            </span>
          )}
        </div>
        
        {/* Mapping explanation */}
        {snapshot.phase === 'compute' && snapshot.active_pe_count > 0 && (
          <div style={{
            padding: '6px 10px',
            background: '#F8FAFC',
            borderRadius: '4px',
            fontSize: '9px',
            fontFamily: 'monospace',
            color: '#64748B',
            border: '1px solid #E2E8F0',
          }}>
            <span style={{ color: '#10B981', fontWeight: 600 }}>Mapping:</span> PE(i,j) computes C[i][j]
          </div>
        )}
        
        <div style={{ display: 'inline-block', position: 'relative' }}>
          <div style={{
            display: 'grid',
            gridTemplateColumns: `repeat(${GRID}, ${CELL_SIZE}px)`,
            gap: `${GAP}px`,
            padding: '8px',
            background: '#F8FAFC',
            borderRadius: '6px',
            border: '1px solid #E2E8F0',
          }}>
            {peStates.map((pe, idx) => {
              const row = Math.floor(idx / GRID)
              const col = idx % GRID
              return (
                <PECell
                  key={`${row}-${col}`}
                  pe={pe}
                  selected={!!(selectedPE && selectedPE[0] === row && selectedPE[1] === col)}
                  viewMode={viewMode}
                  onClick={() => onSelectPE([row, col])}
                />
              )
            })}
          </div>
        </div>
      </div>

      {/* Color Legend */}
      <div style={{
        display: 'flex',
        gap: '16px',
        padding: '8px 12px',
        background: '#F8FAFC',
        borderRadius: '4px',
        fontSize: '9px',
        fontFamily: 'monospace',
        color: '#64748B',
        flexWrap: 'wrap',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          <div style={{ width: '12px', height: '12px', background: '#10B981', borderRadius: '2px' }} />
          Active (MAC)
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          <div style={{ width: '12px', height: '12px', background: '#F59E0B', borderRadius: '2px' }} />
          Stalled
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          <div style={{ width: '12px', height: '12px', background: '#A78BFA', borderRadius: '2px' }} />
          Writeback
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          <div style={{ width: '12px', height: '12px', background: '#CBD5E1', borderRadius: '2px' }} />
          Idle
        </div>
      </div>
    </div>
  )
}
