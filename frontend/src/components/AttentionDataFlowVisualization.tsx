import React from 'react'
import type { CycleSnapshot } from '../types/simulation'

interface Props {
  snapshot: CycleSnapshot | null
}

export default function AttentionDataFlowVisualization({ snapshot }: Props) {
  if (!snapshot || snapshot.operation !== 'attention') {
    return null
  }

  const phase = snapshot.attention_phase ?? 'QK_T'
  const phaseDescription: Record<string, { 
    title: string
    description: string
    color: string
    icon: string
    bgGradient: string
    borderColor: string
  }> = {
    QK_T: {
      title: 'Phase A: Q × K^T',
      description: 'Computing attention scores via row-to-row dot products',
      color: '#1E40AF',
      icon: '🔢',
      bgGradient: 'linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%)',
      borderColor: '#3B82F6',
    },
    softmax: {
      title: 'Phase B: Softmax Normalization',
      description: 'Normalizing scores to attention weights using dedicated hardware',
      color: '#92400E',
      icon: '⚙️',
      bgGradient: 'linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%)',
      borderColor: '#F59E0B',
    },
    SV: {
      title: 'Phase C: Attention_Weights ⊙ V',
      description: 'Computing weighted sum of values via element-wise multiplication',
      color: '#6B21A8',
      icon: '✨',
      bgGradient: 'linear-gradient(135deg, #F3E8FF 0%, #EDE9FE 100%)',
      borderColor: '#8B5CF6',
    },
  }

  const currentPhase = phaseDescription[phase] || phaseDescription.QK_T

  return (
    <div style={{
      padding: '0',
      background: currentPhase.bgGradient,
      borderRadius: '12px',
      marginBottom: '16px',
      border: `3px solid ${currentPhase.borderColor}`,
      boxShadow: `0 4px 15px ${currentPhase.borderColor}33`,
      overflow: 'hidden',
    }}>
      {/* Header */}
      <div style={{
        padding: '16px',
        background: `linear-gradient(135deg, ${currentPhase.borderColor}15 0%, ${currentPhase.borderColor}08 100%)`,
        borderBottom: `2px solid ${currentPhase.borderColor}`,
        display: 'flex',
        alignItems: 'center',
        gap: '12px',
      }}>
        <div style={{
          fontSize: '28px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          width: '48px',
          height: '48px',
          background: `${currentPhase.borderColor}20`,
          borderRadius: '8px',
          border: `2px solid ${currentPhase.borderColor}`,
        }}>
          {currentPhase.icon}
        </div>
        <div>
          <div style={{
            fontSize: '13px',
            fontWeight: 800,
            color: currentPhase.color,
            fontFamily: 'monospace',
            letterSpacing: '0.05em',
          }}>
            {currentPhase.title}
          </div>
          <div style={{
            fontSize: '10px',
            color: '#475569',
            fontFamily: 'monospace',
            marginTop: '4px',
          }}>
            {currentPhase.description}
          </div>
        </div>
      </div>

      {/* Hardware Components Visualization */}
      <div style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '16px',
        padding: '16px',
      }}>
        {/* SRAM Input */}
        <div style={{
          padding: '14px',
          background: 'linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%)',
          border: '2px solid #10B981',
          borderRadius: '8px',
          fontSize: '10px',
          fontFamily: 'monospace',
          boxShadow: '0 2px 8px #10B98120',
        }}>
          <div style={{ fontWeight: 700, color: '#065F46', marginBottom: '6px', fontSize: '11px' }}>
            📦 SRAM Buffer (Input)
          </div>
          <div style={{ color: '#047857', fontSize: '9px', lineHeight: '1.5' }}>
            Stores input matrices and intermediate results
          </div>
        </div>

        {/* Arrow */}
        <div style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          height: '24px',
          color: currentPhase.borderColor,
          fontSize: '18px',
          fontWeight: 700,
          animation: 'pulse 2s infinite',
        }}>
          ⬇️
        </div>

        {/* Active Hardware Component */}
        {phase === 'QK_T' && (
          <div style={{
            padding: '14px',
            background: 'linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%)',
            border: `3px solid #3B82F6`,
            borderRadius: '8px',
            fontSize: '10px',
            fontFamily: 'monospace',
            boxShadow: '0 4px 12px #3B82F620',
          }}>
            <div style={{ fontWeight: 700, color: '#1D4ED8', marginBottom: '6px', fontSize: '11px' }}>
              🔲 PE Array (8×8 Processing Elements)
            </div>
            <div style={{ color: '#1E40AF', fontSize: '9px', marginBottom: '8px', lineHeight: '1.5' }}>
              Performing matrix multiplication: Q × K^T
            </div>
            <div style={{
              fontSize: '8px',
              color: '#1E40AF',
              background: '#BFDBFE',
              padding: '6px 8px',
              borderRadius: '4px',
              marginTop: '4px',
              border: '1px solid #60A5FA',
              fontWeight: 600,
            }}>
              ⚡ At k-step k: PE[i][j] receives Q[i][k] and K[j][k]
            </div>
          </div>
        )}

        {phase === 'softmax' && (
          <div style={{
            padding: '14px',
            background: 'linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%)',
            border: `3px solid #F59E0B`,
            borderRadius: '8px',
            fontSize: '10px',
            fontFamily: 'monospace',
            boxShadow: '0 4px 12px #F59E0B20',
          }}>
            <div style={{ fontWeight: 700, color: '#92400E', marginBottom: '6px', fontSize: '11px' }}>
              ⚙️ Dedicated Softmax Unit (Specialized Hardware)
            </div>
            <div style={{ color: '#B45309', fontSize: '9px', marginBottom: '8px', lineHeight: '1.5' }}>
              Independent from PE array, operates in parallel
            </div>
            <div style={{
              fontSize: '8px',
              color: '#92400E',
              background: '#FCD34D',
              padding: '6px 8px',
              borderRadius: '4px',
              marginTop: '4px',
              border: '1px solid #F59E0B',
              fontWeight: 600,
            }}>
              ⚡ Pipeline: Find max → Subtract max → Exp → Sum → Normalize
            </div>
            <div style={{
              fontSize: '8px',
              color: '#DC2626',
              background: '#FCA5A5',
              padding: '6px 8px',
              borderRadius: '4px',
              marginTop: '6px',
              border: '2px solid #DC2626',
              fontWeight: 700,
            }}>
              ⚠️ PE Array Status: IDLE during softmax phase
            </div>
          </div>
        )}

        {phase === 'SV' && (
          <div style={{
            padding: '14px',
            background: 'linear-gradient(135deg, #F3E8FF 0%, #EDE9FE 100%)',
            border: `3px solid #8B5CF6`,
            borderRadius: '8px',
            fontSize: '10px',
            fontFamily: 'monospace',
            boxShadow: '0 4px 12px #8B5CF620',
          }}>
            <div style={{ fontWeight: 700, color: '#6B21A8', marginBottom: '6px', fontSize: '11px' }}>
              🔲 PE Array (8×8 Processing Elements)
            </div>
            <div style={{ color: '#7E22CE', fontSize: '9px', marginBottom: '8px', lineHeight: '1.5' }}>
              Performing element-wise multiplication: Attention_Weights ⊙ V
            </div>
            <div style={{
              fontSize: '8px',
              color: '#6B21A8',
              background: '#D8B4FE',
              padding: '6px 8px',
              borderRadius: '4px',
              marginTop: '4px',
              border: '1px solid #8B5CF6',
              fontWeight: 600,
            }}>
              ⚡ At k-step k: PE[i][j] receives Attention_Weights[i][k] and V[k][j]
            </div>
          </div>
        )}

        {/* Arrow */}
        <div style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          height: '24px',
          color: currentPhase.borderColor,
          fontSize: '18px',
          fontWeight: 700,
          animation: 'pulse 2s infinite',
        }}>
          ⬇️
        </div>

        {/* Output */}
        <div style={{
          padding: '14px',
          background: 'linear-gradient(135deg, #F0FDF4 0%, #D1FAE5 100%)',
          border: '2px solid #10B981',
          borderRadius: '8px',
          fontSize: '10px',
          fontFamily: 'monospace',
          boxShadow: '0 2px 8px #10B98120',
        }}>
          <div style={{ fontWeight: 700, color: '#065F46', marginBottom: '6px', fontSize: '11px' }}>
            📦 SRAM Buffer (Output)
          </div>
          <div style={{ color: '#047857', fontSize: '9px', lineHeight: '1.5' }}>
            {phase === 'QK_T' && '✓ Stores attention scores (Q × K^T)'}
            {phase === 'softmax' && '✓ Stores normalized attention weights'}
            {phase === 'SV' && '✓ Stores final attention output'}
          </div>
        </div>
      </div>

      {/* Key Insight */}
      <div style={{
        margin: '16px',
        padding: '12px',
        background: `linear-gradient(135deg, ${currentPhase.borderColor}10 0%, ${currentPhase.borderColor}05 100%)`,
        borderRadius: '8px',
        borderLeft: `4px solid ${currentPhase.borderColor}`,
        fontSize: '9px',
        color: '#1E293B',
        fontFamily: 'monospace',
        border: `1px solid ${currentPhase.borderColor}40`,
      }}>
        <div style={{ fontWeight: 700, marginBottom: '6px', fontSize: '10px', color: currentPhase.color }}>
          💡 Key Insight:
        </div>
        <div style={{ lineHeight: '1.6', color: '#334155' }}>
          {phase === 'QK_T' && '🔹 PE array computes row-to-row dot products (Q[i] · K[j]) in parallel across all PEs'}
          {phase === 'softmax' && '🔹 Softmax happens in dedicated hardware, NOT in PE array. PE array is IDLE while softmax unit processes'}
          {phase === 'SV' && '🔹 Element-wise multiplication is computed as standard matrix multiplication on PE array (same dataflow as Phase A)'}
        </div>
      </div>

      <style>{`
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.6; }
        }
      `}</style>
    </div>
  )
}
