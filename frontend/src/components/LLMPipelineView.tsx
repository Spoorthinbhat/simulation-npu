import React, { useMemo, useState, useRef } from 'react'
import type { CycleSnapshot, SimulationResult, PEState } from '../types/simulation'
import { useSimStore } from '../store/simulationStore'

/**
 * LLMPipelineView — Deep interactive visualization
 *
 * Layout:
 *   ┌──────────────────────────────────────────────────────────────────────┐
 *   │  Header: prompt → generated + model config                          │
 *   ├──────────────────────────────────────────────────────────────────────┤
 *   │  Stage pipeline bar (clickable)                                     │
 *   ├──────────────────────────────────────────────────────────────────────┤
 *   │  Token strip + KV cache indicators                                  │
 *   ├──────────────────────────────────────────────────────────────────────┤
 *   │  DRAM ↔ SRAM data flow (animated when DMA active)                   │
 *   ├──────────────────────────────────────────────────────────────────────┤
 *   │  8×8 PE Grid (clickable PEs)  │  PE Detail / Computation Trace      │
 *   ├──────────────────────────────────────────────────────────────────────┤
 *   │  Stage detail panel  │  KV cache + DMA + Cycle metadata             │
 *   └──────────────────────────────────────────────────────────────────────┘
 */

interface Props {
  snapshot: CycleSnapshot | null
  trace: CycleSnapshot[]
  simResult: SimulationResult | null
  onJump: (cycle: number) => void
}

// All known stages in pipeline order
const STAGES: { id: string; label: string; icon: string; color: string }[] = [
  { id: 'tokenize',      label: 'Tokenize',     icon: 'Tx', color: '#94A3B8' },
  { id: 'embed',         label: 'Embed',        icon: 'Em', color: '#0EA5E9' },
  { id: 'layernorm',     label: 'LayerNorm',    icon: 'LN', color: '#A78BFA' },
  { id: 'qkv_proj',      label: 'Q/K/V Proj',   icon: 'QK', color: '#F59E0B' },
  { id: 'kv_append',     label: 'KV Cache',     icon: 'KV', color: '#EF4444' },
  { id: 'attention',     label: 'Attention',    icon: 'At', color: '#10B981' },
  { id: 'output_proj',   label: 'O Proj',       icon: 'OP', color: '#F59E0B' },
  { id: 'residual',      label: 'Residual',     icon: 'R+', color: '#64748B' },
  { id: 'mlp_linear1',   label: 'MLP-Up',       icon: 'M1', color: '#F59E0B' },
  { id: 'mlp_gelu',      label: 'GELU',         icon: 'GL', color: '#A78BFA' },
  { id: 'mlp_linear2',   label: 'MLP-Down',     icon: 'M2', color: '#F59E0B' },
  { id: 'output_logits', label: 'LM-Head',      icon: 'LH', color: '#F59E0B' },
  { id: 'argmax',        label: 'Argmax',       icon: 'Ax', color: '#EC4899' },
  { id: 'detokenize',    label: 'Decode',       icon: 'Dc', color: '#0EA5E9' },
]

const GRID = 8

function findStageStart(trace: CycleSnapshot[], stageId: string): number | null {
  for (let i = 0; i < trace.length; i++) {
    if (trace[i].llm_stage === stageId) return i
  }
  return null
}

function getPEColor(pe: PEState): { bg: string; border: string; glow: string } {
  if (pe.instruction === 'STORE') return { bg: '#FEF3C7', border: '#F59E0B', glow: 'rgba(245,158,11,0.4)' }
  if (pe.instruction === 'RESET') return { bg: '#FEE2E2', border: '#EF4444', glow: 'none' }
  if (pe.active && pe.instruction === 'MAC') return { bg: '#D1FAE5', border: '#10B981', glow: 'rgba(16,185,129,0.5)' }
  if (pe.active && (pe.instruction === 'LOAD_A' || pe.instruction === 'LOAD_B')) return { bg: '#DBEAFE', border: '#3B82F6', glow: 'rgba(59,130,246,0.4)' }
  if (pe.stall) return { bg: '#FEF2F2', border: '#F87171', glow: 'none' }
  return { bg: '#F8FAFC', border: '#E2E8F0', glow: 'none' }
}

const LLMPipelineView: React.FC<Props> = ({ snapshot, trace, simResult, onJump }) => {
  const summary = simResult?.summary
  const [selectedPE, setSelectedPE] = useState<[number, number] | null>(null)
  const [voiceSpeed, setVoiceSpeed] = useState(1.0)
  const [voiceVolume, setVoiceVolume] = useState(1.0)
  const [isSpeaking, setIsSpeaking] = useState(false)

  // Voice mode lives in the global store so the Timeline/App playback timers
  // can be disabled while narration drives cycle advancement.
  const voiceEnabled = useSimStore((s) => s.voiceMode)
  const setVoiceEnabled = useSimStore((s) => s.setVoiceMode)
  const playing = useSimStore((s) => s.playing)
  const setPlaying = useSimStore((s) => s.setPlaying)
  const currentCycle = useSimStore((s) => s.currentCycle)
  const setCurrentCycle = useSimStore((s) => s.setCurrentCycle)
  const narrationLockRef = useRef(false)

  const stageCounts = useMemo(() => {
    const c: Record<string, number> = {}
    for (const s of trace) {
      const k = s.llm_stage ?? '?'
      c[k] = (c[k] ?? 0) + 1
    }
    return c
  }, [trace])

  const stage = snapshot?.llm_stage
  const tokIdx = snapshot?.token_idx ?? 0
  const kv = snapshot?.kv_cache_size ?? 0

  // Find the selected PE state
  const selectedPEState = useMemo(() => {
    if (!snapshot || !selectedPE) return null
    return snapshot.pe_states.find(
      (p) => p.pe_id[0] === selectedPE[0] && p.pe_id[1] === selectedPE[1]
    ) ?? null
  }, [snapshot, selectedPE])

  // Compute history of the selected PE across the trace
  const peHistory = useMemo(() => {
    if (!selectedPE || trace.length === 0) return []
    const [r, c] = selectedPE
    const startIdx = Math.max(0, (snapshot?.cycle ?? 0) - 9)
    const endIdx = Math.min(trace.length, startIdx + 10)
    return trace.slice(startIdx, endIdx).map((s) => {
      const pe = s.pe_states.find((p) => p.pe_id[0] === r && p.pe_id[1] === c)
      return { cycle: s.cycle, pe, stage: s.llm_stage, phase: s.phase, desc: s.description }
    })
  }, [selectedPE, trace, snapshot])

  // Voice narration logic. `onComplete` fires when narration finishes (or
  // immediately if speech is unavailable) so playback can advance one cycle.
  const speak = (text: string, onComplete?: () => void) => {
    if (!window.speechSynthesis) { onComplete?.(); return }

    // Cancel any ongoing speech
    window.speechSynthesis.cancel()

    const utterance = new SpeechSynthesisUtterance(text)
    utterance.rate = voiceSpeed
    utterance.volume = voiceVolume
    utterance.pitch = 1.0

    const voices = window.speechSynthesis.getVoices()
    const preferredVoice = voices.find(voice =>
      voice.name.includes('Google') ||
      voice.name.includes('Microsoft') ||
      voice.name.includes('Samantha') ||
      voice.lang.includes('en')
    )
    if (preferredVoice) utterance.voice = preferredVoice

    setIsSpeaking(true)
    utterance.onend = () => {
      setIsSpeaking(false)
      onComplete?.()
    }
    utterance.onerror = () => {
      setIsSpeaking(false)
      onComplete?.()
    }

    window.speechSynthesis.speak(utterance)
  }

  // Build a deep, optimization-focused narration string for a snapshot.
  const buildNarration = (snap: CycleSnapshot): string => {
    const meta = (snap.llm_meta ?? {}) as Record<string, any>
    const stage = snap.llm_stage
    const phase = snap.phase
    const activePEs = snap.active_pe_count
    const tokenIdx = snap.token_idx ?? 0
    const kvSize = snap.kv_cache_size ?? 0
    const xfer = snap.dma_transfers?.[0]

    let n = `Cycle ${snap.cycle}. `

    switch (stage) {
      case 'tokenize':
        n += `Tokenization. The input text is split into ${meta.n_tokens ?? 'several'} token IDs by the CPU. No NPU compute or memory traffic yet; the token IDs are the only data produced.`
        break
      case 'embed':
        n += `Embedding lookup for token index ${tokenIdx}, token ID ${meta.token_id ?? '?'}. `
        n += `The DMA engine gathers one ${meta.d_model ?? 32}-dimensional row out of the ${meta.vocab_size_shown ?? 'vocab'}-by-${meta.d_model ?? 32} embedding table in DRAM and writes it into an SRAM scratch buffer. `
        n += `This is a pure memory movement: ${xfer ? xfer.bytes : (meta.d_model ?? 32) * 4} bytes travel from DRAM to SRAM. For optimization, note that embedding gathers are bandwidth bound and have no compute to hide behind, so batching token lookups or keeping hot rows resident in SRAM reduces stalls.`
        break
      case 'layernorm':
        n += `Layer normalization on the dedicated normalization unit, sub-step ${meta.substep ?? ''}. `
        if (meta.mean != null) n += `The running mean is ${Number(meta.mean).toFixed(3)}. `
        if (meta.var != null) n += `The variance is ${Number(meta.var).toFixed(3)}. `
        n += `Data stays inside SRAM and registers, so there is no DRAM traffic. The vector is read, normalized, then scaled and shifted. Because this is element-wise and memory-light, it is a good candidate to fuse with the following projection to avoid a round trip to SRAM.`
        break
      case 'qkv_proj':
        n += `Query, Key and Value projection. `
        if (phase === 'load') {
          n += `Right now the DMA engine is loading a weight tile from DRAM into SRAM: ${xfer ? xfer.label : 'a weight tile'}, about ${xfer ? xfer.bytes : 0} bytes. The PE array is idle, waiting for these weights. This load-then-compute gap is a classic optimization target: double-buffering the next weight tile while the current one computes would hide this latency.`
        } else if (phase === 'compute') {
          n += `${activePEs} processing elements are now multiplying the input activation by the weight tile. Each PE holds one activation in register A and one weight in register B, multiplies them, and accumulates into its local accumulator. The activation is reused across the row, which is why output-stationary dataflow is efficient here.`
        } else {
          n += `The freshly computed projection results are being written from the PE accumulators back into SRAM.`
        }
        break
      case 'kv_append':
        n += `Writing the new Key and Value vectors into the KV cache in SRAM. The cache now holds ${kvSize} tokens. `
        n += `Roughly ${meta.bytes_written ?? 'some'} bytes are appended. The KV cache is the single most memory-hungry structure in autoregressive decoding: it grows by one row of K and one row of V every token, so cache layout, quantization, and eviction policy are prime optimization levers.`
        break
      case 'attention':
        n += `Self-attention, sub-step ${meta.substep ?? ''}`
        if (snap.head_idx != null) n += `, head ${snap.head_idx}`
        n += `. The current query is compared against all ${meta.T_cached ?? kvSize} cached keys to produce scores, those scores are softmaxed into weights, and the weights blend the cached values into a context vector. `
        n += `Reads scale with the number of cached tokens, so attention becomes memory bound as the sequence grows. Flash-attention style tiling that keeps scores in SRAM avoids materializing the full score matrix.`
        break
      case 'output_proj':
        n += `Output projection. The concatenated attention heads are projected back to the model dimension on the PE array, then written to SRAM, ready to be added to the residual stream.`
        break
      case 'residual':
        n += `Residual addition. The block output is added element-wise to the skip connection that bypassed this block. This is a light SRAM-to-SRAM operation and is usually fused with the neighboring layer norm or projection to save a memory pass.`
        break
      case 'mlp_linear1':
        n += `First MLP layer. The hidden dimension expands from ${meta.M != null ? meta.K : (meta.d_in ?? 32)} up to ${meta.N ?? meta.d_out ?? 64}. `
        n += `This is the largest weight matrix in the block, so its weights dominate DRAM traffic. Weight streaming and quantization here give the biggest bandwidth wins.`
        break
      case 'mlp_gelu':
        n += `GELU activation applied element-wise on the activation unit. No DRAM traffic; the tensor stays in SRAM. Fusing GELU with the surrounding matrix multiplies keeps the data on-chip and avoids extra memory passes.`
        break
      case 'mlp_linear2':
        n += `Second MLP layer projecting the hidden dimension back down to the model dimension. Results return to SRAM to feed the next residual add.`
        break
      case 'output_logits':
        n += `Language-model head. The final hidden state is multiplied by the ${meta.vocab_size ?? 64}-wide output matrix to produce one logit per vocabulary token. This projection reads a large weight matrix from DRAM and is bandwidth heavy.`
        break
      case 'argmax':
        n += `Argmax over the logits selects the next token, ID ${meta.next_token ?? '?'}. This is a cheap reduction on the control unit. In production this is where sampling, temperature, and top-k would live.`
        break
      case 'detokenize':
        n += `Detokenization converts token ID ${meta.next_token_id ?? '?'} back into text. The generated sequence so far is updated, and the pipeline loops to produce the next token.`
        break
      default:
        n += `Processing the ${stage || 'current'} stage with ${activePEs} active processing elements.`
    }

    // Phase-level memory/compute summary for optimization framing.
    if (phase === 'load' && snap.dma_active) {
      n += ` Memory movement: DRAM to SRAM, ${Math.round((snap.dma_progress || 0) * 100)} percent complete.`
    } else if (phase === 'compute' && activePEs > 0) {
      n += ` Compute bound: ${activePEs} of 64 PEs busy, no DRAM traffic.`
    } else if (phase === 'writeback' || phase === 'store') {
      n += ` Writing results from PE accumulators into SRAM.`
    }

    return n
  }

  const generateNarration = () => {
    if (!snapshot) return
    speak(buildNarration(snapshot))
  }

  // Voice-driven playback: when voice mode is ON and playing, narrate the
  // current cycle and only advance once narration finishes. This guarantees
  // each cycle is fully explained before moving on.
  React.useEffect(() => {
    if (!voiceEnabled || !snapshot) return
    if (narrationLockRef.current) return
    narrationLockRef.current = true

    const timer = setTimeout(() => {
      speak(buildNarration(snapshot), () => {
        narrationLockRef.current = false
        // Advance only if still auto-playing and not at the end.
        if (useSimStore.getState().playing && useSimStore.getState().voiceMode) {
          const { currentCycle: cur, trace: tr } = useSimStore.getState()
          if (cur >= tr.length - 1) {
            setPlaying(false)
          } else {
            setCurrentCycle(cur + 1)
          }
        }
      })
    }, 350)

    return () => {
      clearTimeout(timer)
      narrationLockRef.current = false
      if (window.speechSynthesis) window.speechSynthesis.cancel()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [snapshot?.cycle, voiceEnabled, playing])

  // Stop narration when voice is turned off.
  React.useEffect(() => {
    if (!voiceEnabled && window.speechSynthesis) {
      window.speechSynthesis.cancel()
      setIsSpeaking(false)
      narrationLockRef.current = false
    }
  }, [voiceEnabled])

  if (!snapshot || !summary) {
    return (
      <div style={{ padding: 24, color: '#64748B', fontFamily: 'monospace', fontSize: 13 }}>
        Run the LLM simulation to see the pipeline.
      </div>
    )
  }

  return (
    <div style={{ padding: 16, fontFamily: 'monospace', color: '#1E293B' }}>
      {/* Header */}
      <Header summary={summary} />

      {/* Stage pipeline bar */}
      <StagePipeline
        currentStage={stage}
        counts={stageCounts}
        onJump={(sid) => {
          const c = findStageStart(trace, sid)
          if (c !== null) onJump(c)
        }}
      />

      {/* Token strip */}
      <TokenStrip summary={summary} tokIdx={tokIdx} kv={kv} />

      {/* Voice Controls */}
      <VoiceControlsPanel
        voiceEnabled={voiceEnabled}
        setVoiceEnabled={setVoiceEnabled}
        voiceSpeed={voiceSpeed}
        setVoiceSpeed={setVoiceSpeed}
        voiceVolume={voiceVolume}
        setVoiceVolume={setVoiceVolume}
        onSpeakNow={generateNarration}
        currentStage={stage}
        isSpeaking={isSpeaking}
        playing={playing}
        narrationText={buildNarration(snapshot)}
      />

      {/* DRAM ↔ SRAM Data Flow */}
      <DataFlowPanel snapshot={snapshot} />

      {/* Deep data-movement + optimization panel */}
      <DataMovementPanel snapshot={snapshot} summary={summary} />

      {/* PE Grid + PE Detail (side by side) */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginTop: 16 }}>
        <PEGridPanel
          snapshot={snapshot}
          selectedPE={selectedPE}
          onSelectPE={setSelectedPE}
        />
        <PEDetailPanel
          selectedPE={selectedPE}
          peState={selectedPEState}
          snapshot={snapshot}
          peHistory={peHistory}
          onClose={() => setSelectedPE(null)}
        />
      </div>

      {/* Stage detail + right panels */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 320px', gap: 16, marginTop: 16 }}>
        <StageDetail snapshot={snapshot} />
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <KVCachePanel snapshot={snapshot} summary={summary} />
          <DMAProgressPanel snapshot={snapshot} />
          <CycleMetaPanel snapshot={snapshot} />
        </div>
      </div>
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// Voice Controls Panel
// ────────────────────────────────────────────────────────────────────────────
function VoiceControlsPanel({
  voiceEnabled, setVoiceEnabled, voiceSpeed, setVoiceSpeed, voiceVolume, setVoiceVolume,
  onSpeakNow, currentStage, isSpeaking, playing, narrationText,
}: {
  voiceEnabled: boolean
  setVoiceEnabled: (enabled: boolean) => void
  voiceSpeed: number
  setVoiceSpeed: (speed: number) => void
  voiceVolume: number
  setVoiceVolume: (volume: number) => void
  onSpeakNow: () => void
  currentStage?: string
  isSpeaking: boolean
  playing: boolean
  narrationText: string
}) {
  // Initialize voices on first render
  React.useEffect(() => {
    if (window.speechSynthesis) {
      window.speechSynthesis.getVoices()
    }
  }, [])

  return (
    <div style={{
      border: '1px solid #E2E8F0', borderRadius: 8, padding: 12, background: '#FFFFFF',
      marginTop: 12,
    }}>
      <div style={{ fontSize: 10, color: '#64748B', marginBottom: 8, display: 'flex', justifyContent: 'space-between' }}>
        <span>🎤 VOICE NARRATION</span>
        <span style={{ color: voiceEnabled ? '#10B981' : '#94A3B8', fontWeight: 600 }}>
          {voiceEnabled ? 'ON' : 'OFF'}
        </span>
      </div>

      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 10 }}>
        {/* Enable/Disable Toggle */}
        <button
          onClick={() => setVoiceEnabled(!voiceEnabled)}
          style={{
            padding: '6px 12px',
            background: voiceEnabled ? '#10B981' : '#F1F5F9',
            border: `1px solid ${voiceEnabled ? '#059669' : '#E2E8F0'}`,
            borderRadius: 6,
            color: voiceEnabled ? '#FFFFFF' : '#64748B',
            fontSize: 11,
            fontWeight: 600,
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            gap: 6,
          }}
        >
          <span>{voiceEnabled ? '🔊' : '🔇'}</span>
          {voiceEnabled ? 'Voice ON' : 'Voice OFF'}
        </button>

        {/* Speak Now Button */}
        <button
          onClick={onSpeakNow}
          disabled={!voiceEnabled}
          style={{
            padding: '6px 12px',
            background: voiceEnabled ? '#3B82F6' : '#F8FAFC',
            border: `1px solid ${voiceEnabled ? '#2563EB' : '#E2E8F0'}`,
            borderRadius: 6,
            color: voiceEnabled ? '#FFFFFF' : '#CBD5E1',
            fontSize: 11,
            fontWeight: 600,
            cursor: voiceEnabled ? 'pointer' : 'not-allowed',
          }}
        >
          🎙️ Explain Now
        </button>

        {/* Speaking indicator */}
        {voiceEnabled && isSpeaking && (
          <div style={{
            padding: '4px 10px', background: '#ECFDF5', border: '1px solid #6EE7B7',
            borderRadius: 4, fontSize: 10, color: '#059669', fontWeight: 600,
            display: 'flex', alignItems: 'center', gap: 6,
          }}>
            <span style={{
              width: 8, height: 8, borderRadius: '50%', background: '#10B981',
              display: 'inline-block', animation: 'pulse 1s infinite',
            }} />
            Narrating…
          </div>
        )}

        {/* Current Stage Indicator */}
        <div style={{
          padding: '4px 8px',
          background: '#F0F9FF',
          border: '1px solid #BAE6FD',
          borderRadius: 4,
          fontSize: 10,
          color: '#0369A1',
          marginLeft: 'auto',
        }}>
          Stage: {currentStage?.toUpperCase() || 'NONE'}
        </div>
      </div>

      {/* Voice-paced playback note */}
      {voiceEnabled && (
        <div style={{
          marginBottom: 10, padding: '6px 10px', background: '#FFFBEB',
          border: '1px solid #FDE68A', borderRadius: 6, fontSize: 10, color: '#92400E',
          display: 'flex', alignItems: 'center', gap: 6,
        }}>
          <span>⏱️</span>
          <span>
            <b>Voice-paced mode:</b> playback speed is locked. Each cycle is fully
            explained before advancing. Press <b>Play</b> to auto-advance through narrated cycles,
            or step manually. Turn voice off to re-enable speed controls.
          </span>
        </div>
      )}

      {/* Controls Row */}
      {voiceEnabled && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
          {/* Voice Rate Control (how fast the voice talks — not playback speed) */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <label style={{ fontSize: 9, color: '#64748B', fontWeight: 600 }}>
              Voice Rate: {voiceSpeed.toFixed(1)}x
            </label>
            <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
              <span style={{ fontSize: 8, color: '#94A3B8' }}>0.5</span>
              <input
                type="range"
                min="0.5"
                max="2.0"
                step="0.1"
                value={voiceSpeed}
                onChange={(e) => setVoiceSpeed(parseFloat(e.target.value))}
                style={{ flex: 1, height: 4 }}
              />
              <span style={{ fontSize: 8, color: '#94A3B8' }}>2.0</span>
            </div>
          </div>

          {/* Volume Control */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <label style={{ fontSize: 9, color: '#64748B', fontWeight: 600 }}>
              Volume: {Math.round(voiceVolume * 100)}%
            </label>
            <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
              <span style={{ fontSize: 8, color: '#94A3B8' }}>0</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={voiceVolume}
                onChange={(e) => setVoiceVolume(parseFloat(e.target.value))}
                style={{ flex: 1, height: 4 }}
              />
              <span style={{ fontSize: 8, color: '#94A3B8' }}>100</span>
            </div>
          </div>
        </div>
      )}

      {/* Info Box */}
      <div style={{
        marginTop: 8,
        padding: '6px 8px',
        background: '#F8FAFC',
        borderRadius: 4,
        fontSize: 9,
        color: '#64748B',
        border: '1px solid #E2E8F0',
        lineHeight: 1.4,
      }}>
        {voiceEnabled
          ? '🎧 Voice narration explains each stage and cycle automatically. Use "Explain Now" for immediate narration.'
          : '🔇 Enable voice narration to hear explanations of what\'s happening in the LLM pipeline.'}
      </div>

      {/* Live transcript of what is being narrated */}
      {voiceEnabled && (
        <div style={{
          marginTop: 8, padding: '8px 10px', background: '#0F172A', borderRadius: 6,
          fontSize: 11, color: '#E2E8F0', lineHeight: 1.5, maxHeight: 90, overflow: 'auto',
          border: '1px solid #1E293B',
        }}>
          <span style={{ color: '#38BDF8', fontWeight: 700 }}>▶ </span>
          {narrationText}
        </div>
      )}
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// Header
// ────────────────────────────────────────────────────────────────────────────
function Header({ summary }: { summary: NonNullable<SimulationResult['summary']> }) {
  return (
    <div style={{
      border: '1px solid #E2E8F0', borderRadius: 8, padding: '12px 16px',
      background: 'linear-gradient(90deg, #F8FAFC, #F1F5F9)', marginBottom: 12,
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 16, flexWrap: 'wrap' }}>
        <div>
          <div style={{ fontSize: 10, color: '#64748B', textTransform: 'uppercase', letterSpacing: 1 }}>
            Prompt → Generated
          </div>
          <div style={{ fontSize: 16, marginTop: 4 }}>
            <span style={{ color: '#1E293B' }}>"{summary.prompt_text}"</span>
            <span style={{ color: '#94A3B8', margin: '0 8px' }}>→</span>
            <span style={{
              color: '#0EA5E9', fontWeight: 700, background: '#E0F2FE',
              padding: '2px 8px', borderRadius: 4,
            }}>
              "{summary.generated_text}"
            </span>
          </div>
          <div style={{ fontSize: 10, color: '#64748B', marginTop: 4 }}>
            prompt_ids = [{summary.prompt_token_ids.join(', ')}]
            &nbsp;|&nbsp; generated_ids = [{summary.generated_ids.join(', ')}]
          </div>
        </div>
        <div style={{ fontSize: 10, color: '#475569', textAlign: 'right' }}>
          <div><b>d_model</b> = {summary.config.d_model}</div>
          <div><b>n_heads</b> = {summary.config.n_heads} x d_head={summary.config.d_head}</div>
          <div><b>mlp_hidden</b> = {summary.config.mlp_hidden}</div>
          <div><b>vocab</b> = {summary.config.vocab_size}</div>
          <div><b>total cycles</b> = {summary.total_cycles}</div>
        </div>
      </div>
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// Horizontal stage pipeline
// ────────────────────────────────────────────────────────────────────────────
function StagePipeline({
  currentStage, counts, onJump,
}: {
  currentStage?: string
  counts: Record<string, number>
  onJump: (id: string) => void
}) {
  return (
    <div style={{
      border: '1px solid #E2E8F0', borderRadius: 8, padding: 12, background: '#FFFFFF',
      marginBottom: 12,
    }}>
      <div style={{ fontSize: 10, color: '#64748B', marginBottom: 8 }}>
        LLM EXECUTION PIPELINE — click a stage to jump
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
        {STAGES.map((s, i) => {
          const isCur = s.id === currentStage
          const count = counts[s.id] ?? 0
          const isActive = count > 0
          return (
            <React.Fragment key={s.id}>
              <div
                onClick={() => isActive && onJump(s.id)}
                style={{
                  cursor: isActive ? 'pointer' : 'default',
                  padding: '6px 8px',
                  borderRadius: 6,
                  border: `2px solid ${isCur ? s.color : '#E2E8F0'}`,
                  background: isCur ? s.color : isActive ? '#F8FAFC' : '#F1F5F9',
                  color: isCur ? '#FFFFFF' : isActive ? '#1E293B' : '#CBD5E1',
                  fontWeight: isCur ? 700 : 500,
                  fontSize: 11,
                  minWidth: 70,
                  textAlign: 'center',
                  boxShadow: isCur ? `0 0 0 3px ${s.color}33` : 'none',
                  transition: 'all .15s',
                }}
                title={`${s.label} — ${count} cycles`}
              >
                <div>{s.icon} {s.label}</div>
                <div style={{ fontSize: 9, opacity: isCur ? 0.9 : 0.6, marginTop: 2 }}>
                  {count}c
                </div>
              </div>
              {i < STAGES.length - 1 && (
                <div style={{ alignSelf: 'center', color: '#CBD5E1', fontSize: 12 }}>→</div>
              )}
            </React.Fragment>
          )
        })}
      </div>
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// Token strip
// ────────────────────────────────────────────────────────────────────────────
function TokenStrip({
  summary, tokIdx, kv,
}: {
  summary: NonNullable<SimulationResult['summary']>
  tokIdx: number
  kv: number
}) {
  const prompt = summary.prompt_fed_ids
  const gen = summary.generated_ids
  const allIds = [...prompt, ...gen]
  return (
    <div style={{
      border: '1px solid #E2E8F0', borderRadius: 8, padding: 12, background: '#FFFFFF',
      marginBottom: 12,
    }}>
      <div style={{ fontSize: 10, color: '#64748B', marginBottom: 8 }}>
        TOKEN SEQUENCE — current token = #{tokIdx} &nbsp; · &nbsp; KV-cache = {kv} tokens
      </div>
      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
        {allIds.map((tid, i) => {
          const isPrompt = i < prompt.length
          const isCur = i === tokIdx
          const inCache = i < kv
          return (
            <div key={i} style={{
              padding: '6px 10px',
              borderRadius: 6,
              border: `2px solid ${isCur ? '#0EA5E9' : inCache ? '#10B981' : '#E2E8F0'}`,
              background: isCur ? '#E0F2FE' : inCache ? '#ECFDF5' : '#F8FAFC',
              minWidth: 50, textAlign: 'center',
              fontSize: 11, fontWeight: isCur ? 700 : 500,
              boxShadow: isCur ? '0 0 0 3px #0EA5E933' : 'none',
            }}>
              <div style={{ fontSize: 9, color: '#64748B' }}>
                {isPrompt ? 'prompt' : 'gen'} #{i}
              </div>
              <div style={{ color: '#1E293B' }}>id={tid}</div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// DRAM ↔ SRAM Data Flow Visualization
// ────────────────────────────────────────────────────────────────────────────
function DataFlowPanel({ snapshot }: { snapshot: CycleSnapshot }) {
  const isDMA = snapshot.dma_active
  const pct = Math.round((snapshot.dma_progress ?? 0) * 100)
  const isCompute = snapshot.phase === 'compute'
  const isWriteback = snapshot.phase === 'writeback' || snapshot.phase === 'store'
  const transfers = snapshot.dma_transfers ?? []

  // Determine flow direction and color
  let flowDir: 'dram-to-sram' | 'sram-to-pe' | 'pe-to-sram' | 'idle' = 'idle'
  let flowColor = '#E2E8F0'
  let flowLabel = 'No data movement'
  if (isDMA) {
    flowDir = 'dram-to-sram'
    flowColor = '#3B82F6'
    flowLabel = `Loading: ${transfers[0]?.label ?? 'data'} (${pct}%)`
  } else if (isCompute) {
    flowDir = 'sram-to-pe'
    flowColor = '#10B981'
    flowLabel = 'SRAM feeding PE array'
  } else if (isWriteback) {
    flowDir = 'pe-to-sram'
    flowColor = '#F59E0B'
    flowLabel = 'PE results writing to SRAM'
  }

  const boxStyle = (label: string, bg: string, borderColor: string, active: boolean): React.CSSProperties => ({
    padding: '10px 16px',
    background: active ? bg : '#F8FAFC',
    border: `2px solid ${active ? borderColor : '#E2E8F0'}`,
    borderRadius: 6,
    fontSize: 11,
    fontWeight: 600,
    color: active ? borderColor : '#94A3B8',
    textAlign: 'center',
    minWidth: 80,
    transition: 'all 0.3s ease',
    boxShadow: active ? `0 0 12px ${borderColor}33` : 'none',
  })

  const arrowStyle = (active: boolean, color: string, reverse: boolean): React.CSSProperties => ({
    flex: 1,
    height: 6,
    background: '#F1F5F9',
    borderRadius: 3,
    position: 'relative' as const,
    overflow: 'hidden',
    transform: reverse ? 'scaleX(-1)' : 'none',
  })

  const fillStyle = (active: boolean, color: string, progress: number): React.CSSProperties => ({
    position: 'absolute' as const,
    top: 0, left: 0, bottom: 0,
    width: active ? `${progress}%` : '0%',
    background: `linear-gradient(90deg, ${color}88, ${color})`,
    borderRadius: 3,
    transition: 'width 0.3s ease',
    boxShadow: active ? `0 0 8px ${color}66` : 'none',
  })

  return (
    <div style={{
      border: '1px solid #E2E8F0', borderRadius: 8, padding: 14, background: '#FFFFFF',
      marginTop: 12,
    }}>
      <div style={{ fontSize: 10, color: '#64748B', marginBottom: 10, display: 'flex', justifyContent: 'space-between' }}>
        <span>DATA FLOW — {snapshot.phase_name?.toUpperCase()}</span>
        <span style={{ color: flowColor, fontWeight: 600 }}>{flowLabel}</span>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        {/* DRAM */}
        <div style={boxStyle('DRAM', '#FEE2E2', '#EF4444', flowDir === 'dram-to-sram')}>
          <div style={{ fontSize: 13, fontWeight: 700 }}>DRAM</div>
          <div style={{ fontSize: 9, fontWeight: 400, marginTop: 2 }}>Weights + Embeddings</div>
        </div>

        {/* Arrow: DRAM → SRAM */}
        <div style={{ flex: 1, position: 'relative' }}>
          <div style={arrowStyle(flowDir === 'dram-to-sram', flowColor, false)}>
            <div style={fillStyle(flowDir === 'dram-to-sram', '#3B82F6', pct)} />
          </div>
          {flowDir === 'dram-to-sram' && (
            <div style={{ position: 'absolute', top: -14, left: '50%', transform: 'translateX(-50%)', fontSize: 9, color: '#3B82F6', whiteSpace: 'nowrap' }}>
              {transfers[0]?.bytes ?? 0}B @ 32B/cy
            </div>
          )}
        </div>

        {/* SRAM */}
        <div style={boxStyle('SRAM', '#ECFDF5', '#10B981', flowDir !== 'idle')}>
          <div style={{ fontSize: 13, fontWeight: 700 }}>SRAM</div>
          <div style={{ fontSize: 9, fontWeight: 400, marginTop: 2 }}>On-chip 256KB</div>
          {transfers.length > 0 && isDMA && (
            <div style={{ fontSize: 8, marginTop: 2, color: '#64748B' }}>
              buf: {transfers[0]?.buffer_name}
            </div>
          )}
        </div>

        {/* Arrow: SRAM → PE / PE → SRAM */}
        <div style={{ flex: 1, position: 'relative' }}>
          <div style={arrowStyle(flowDir === 'sram-to-pe' || flowDir === 'pe-to-sram', flowColor, flowDir === 'pe-to-sram')}>
            <div style={fillStyle(flowDir === 'sram-to-pe' || flowDir === 'pe-to-sram', flowDir === 'pe-to-sram' ? '#F59E0B' : '#10B981', 100)} />
          </div>
          {flowDir === 'sram-to-pe' && (
            <div style={{ position: 'absolute', top: -14, left: '50%', transform: 'translateX(-50%)', fontSize: 9, color: '#10B981', whiteSpace: 'nowrap' }}>
              reg_a + reg_b
            </div>
          )}
          {flowDir === 'pe-to-sram' && (
            <div style={{ position: 'absolute', top: -14, left: '50%', transform: 'translateX(-50%)', fontSize: 9, color: '#F59E0B', whiteSpace: 'nowrap' }}>
              accumulator
            </div>
          )}
        </div>

        {/* PE Array */}
        <div style={boxStyle('PE Array', '#DBEAFE', '#3B82F6', isCompute || isWriteback)}>
          <div style={{ fontSize: 13, fontWeight: 700 }}>PE Array</div>
          <div style={{ fontSize: 9, fontWeight: 400, marginTop: 2 }}>
            {snapshot.active_pe_count}/{GRID * GRID} active
          </div>
        </div>
      </div>

      {/* Transfer details */}
      {transfers.length > 0 && isDMA && (
        <div style={{ marginTop: 10, padding: '8px 10px', background: '#F0F9FF', borderRadius: 6, border: '1px solid #BAE6FD' }}>
          {transfers.map((t, i) => (
            <div key={i} style={{ fontSize: 10, color: '#0369A1', display: 'flex', gap: 8 }}>
              <span style={{ fontWeight: 600 }}>{t.source} → {t.dest}</span>
              <span>{t.label}</span>
              <span style={{ marginLeft: 'auto', color: '#64748B' }}>{t.bytes}B</span>
            </div>
          ))}
          <div style={{ marginTop: 4, height: 4, background: '#E0F2FE', borderRadius: 2, overflow: 'hidden' }}>
            <div style={{ height: '100%', width: `${pct}%`, background: '#0EA5E9', borderRadius: 2, transition: 'width 0.3s' }} />
          </div>
        </div>
      )}
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// Deep Data Movement & Optimization Panel
// ────────────────────────────────────────────────────────────────────────────
type DataLoc = 'DRAM' | 'SRAM' | 'PE-REG' | 'PE-ACC' | 'CPU'

interface DataItem {
  name: string
  loc: DataLoc
  shape?: string
  values?: number[]
  color: string
}

interface Lineage {
  inputs: DataItem[]
  op: string
  outputs: DataItem[]
  traffic: { from: DataLoc; to: DataLoc; bytes: number; kind: string } | null
  insight: string
}

const LOC_STYLE: Record<DataLoc, { bg: string; border: string; text: string }> = {
  'DRAM':   { bg: '#FEE2E2', border: '#EF4444', text: '#991B1B' },
  'SRAM':   { bg: '#ECFDF5', border: '#10B981', text: '#065F46' },
  'PE-REG': { bg: '#DBEAFE', border: '#3B82F6', text: '#1E40AF' },
  'PE-ACC': { bg: '#FEF3C7', border: '#F59E0B', text: '#92400E' },
  'CPU':    { bg: '#F1F5F9', border: '#94A3B8', text: '#475569' },
}

function getLineage(snap: CycleSnapshot, dModel: number): Lineage {
  const meta = (snap.llm_meta ?? {}) as Record<string, any>
  const stage = snap.llm_stage
  const phase = snap.phase
  const xfer = snap.dma_transfers?.[0]
  const bytes = xfer?.bytes ?? 0

  switch (stage) {
    case 'tokenize':
      return {
        inputs: [{ name: 'input text', loc: 'CPU', shape: `"${meta.input_text ?? ''}"`, color: '#64748B' }],
        op: 'char/BPE → token IDs',
        outputs: [{ name: 'token_ids', loc: 'CPU', shape: `[${(meta.token_ids ?? []).length}]`, values: meta.token_ids, color: '#0EA5E9' }],
        traffic: null,
        insight: 'Tokenization runs on the CPU/control unit. The only data produced is a short list of integer IDs — negligible memory traffic. The NPU is idle here; in a pipelined system you would overlap tokenization of the next request with NPU compute of the current one.',
      }
    case 'embed':
      return {
        inputs: [{ name: `embedding_table[id=${meta.token_id ?? '?'}]`, loc: 'DRAM', shape: `1×${meta.d_model ?? dModel}`, color: '#EF4444' }],
        op: 'DMA strided gather',
        outputs: [{ name: 'embed_vec', loc: 'SRAM', shape: `1×${meta.d_model ?? dModel}`, values: meta.embedding_vector, color: '#10B981' }],
        traffic: { from: 'DRAM', to: 'SRAM', bytes: bytes || (meta.d_model ?? dModel) * 4, kind: 'embedding row gather' },
        insight: 'A single row is gathered from the huge embedding table in DRAM. This is pure bandwidth with zero compute to hide it, so it stalls the pipeline. Optimizations: keep frequently used token rows resident in SRAM, batch multiple token gathers, or compress/quantize the embedding table to cut bytes moved.',
      }
    case 'layernorm':
      return {
        inputs: [{ name: 'x (pre-norm)', loc: 'SRAM', shape: `1×${dModel}`, values: meta.x_preview, color: '#0EA5E9' }],
        op: `LayerNorm · ${meta.substep ?? ''}`,
        outputs: [{ name: meta.out_preview ? 'y (scaled)' : 'x̂ (normed)', loc: 'SRAM', shape: `1×${dModel}`, values: meta.out_preview ?? meta.normed_preview, color: '#A78BFA' }],
        traffic: null,
        insight: 'LayerNorm reads the activation vector from SRAM, computes mean and variance, normalizes, then scales and shifts — all on-chip with no DRAM traffic. Because it is memory-light and element-wise, fusing it with the following Q/K/V projection avoids writing the normalized vector back to SRAM only to read it again.',
      }
    case 'qkv_proj':
    case 'output_proj':
    case 'mlp_linear1':
    case 'mlp_linear2':
    case 'output_logits': {
      const label = meta.label ?? stage
      if (phase === 'load') {
        return {
          inputs: [{ name: `${label} weights`, loc: 'DRAM', shape: `${meta.K ?? '?'}×${meta.N ?? '?'}`, color: '#EF4444' }],
          op: 'DMA weight tile load',
          outputs: [{ name: 'weight tile', loc: 'SRAM', shape: (meta.tile_shape ?? []).join('×') || '8×8', color: '#10B981' }],
          traffic: { from: 'DRAM', to: 'SRAM', bytes, kind: 'weight tile' },
          insight: 'Weights stream from DRAM into SRAM before the PE array can use them. The PEs sit idle during this load — a bubble. Double-buffering (load tile N+1 while computing tile N) hides this latency; quantizing weights to INT8/INT4 cuts the bytes moved by 2–4×.',
        }
      }
      if (phase === 'compute') {
        return {
          inputs: [
            { name: 'activation (reg_a)', loc: 'PE-REG', shape: `1×${meta.K ?? dModel}`, values: meta.input_preview, color: '#0EA5E9' },
            { name: 'weight tile (reg_b)', loc: 'SRAM', shape: (meta.tile_shape ?? []).join('×') || '8×8', color: '#8B5CF6' },
          ],
          op: `GEMM · MAC ×${meta.k_total ?? meta.K ?? '?'}`,
          outputs: [{ name: 'partial sums', loc: 'PE-ACC', shape: (meta.tile_shape ?? []).join('×') || '8×8', values: meta.output_preview, color: '#F59E0B' }],
          traffic: null,
          insight: 'No DRAM traffic now — the PE array multiplies the on-chip activation by the weight tile and accumulates locally (output-stationary). The activation is reused across the tile row, maximizing data reuse. Keeping accumulation in registers avoids costly partial-sum writebacks to SRAM.',
        }
      }
      return {
        inputs: [{ name: 'PE accumulators', loc: 'PE-ACC', shape: (meta.tile_shape ?? []).join('×') || '8×8', color: '#F59E0B' }],
        op: 'writeback',
        outputs: [{ name: `${label} result`, loc: 'SRAM', shape: `1×${meta.N ?? dModel}`, values: meta.output_preview, color: '#10B981' }],
        traffic: null,
        insight: 'Completed tile results move from PE accumulators into SRAM. If the next op consumes them immediately, keeping them in SRAM (not flushing to DRAM) saves a full round trip.',
      }
    }
    case 'kv_append':
      return {
        inputs: [
          { name: 'K[new]', loc: 'PE-ACC', shape: `1×${dModel}`, values: meta.k_preview, color: '#0EA5E9' },
          { name: 'V[new]', loc: 'PE-ACC', shape: `1×${dModel}`, values: meta.v_preview, color: '#8B5CF6' },
        ],
        op: 'append to KV cache',
        outputs: [{ name: `KV cache (${meta.cache_size_after ?? snap.kv_cache_size} tok)`, loc: 'SRAM', shape: `${meta.cache_size_after ?? snap.kv_cache_size}×${dModel}`, color: '#EF4444' }],
        traffic: { from: 'PE-ACC', to: 'SRAM', bytes: meta.bytes_written ?? dModel * 2 * 4, kind: 'KV append' },
        insight: 'The new key and value vectors are appended to the growing KV cache in SRAM. This cache grows every single token and quickly dominates on-chip memory. Levers: quantize the cache (e.g. INT8/FP8), use paged/block layouts to avoid fragmentation, or evict/compress old tokens for long contexts.',
      }
    case 'attention':
      return {
        inputs: [
          { name: 'Q[current]', loc: 'SRAM', shape: `1×${meta.d_head ?? '?'}`, values: meta.q_preview, color: '#0EA5E9' },
          { name: `K,V cache`, loc: 'SRAM', shape: `${meta.T_cached ?? snap.kv_cache_size}×${meta.d_head ?? '?'}`, color: '#EF4444' },
        ],
        op: `attention · ${meta.substep ?? ''}`,
        outputs: [{ name: meta.ctx_preview ? 'context' : (meta.weights ? 'softmax weights' : 'scores'), loc: 'SRAM', values: meta.ctx_preview ?? meta.weights ?? meta.scores, color: '#10B981' }],
        traffic: null,
        insight: 'Attention reads the whole K/V cache from SRAM for every new query, so its memory traffic grows linearly with sequence length and becomes the bottleneck at long context. Flash-attention tiling keeps the score matrix in SRAM and never writes it to DRAM; multi-query / grouped-query attention shrinks the K/V cache itself.',
      }
    case 'residual':
      return {
        inputs: [
          { name: 'a (skip)', loc: 'SRAM', shape: `1×${dModel}`, values: meta.a_preview, color: '#0EA5E9' },
          { name: 'b (block out)', loc: 'SRAM', shape: `1×${dModel}`, values: meta.b_preview, color: '#8B5CF6' },
        ],
        op: 'element-wise add',
        outputs: [{ name: 'y = a + b', loc: 'SRAM', shape: `1×${dModel}`, values: meta.out_preview, color: '#10B981' }],
        traffic: null,
        insight: 'A cheap element-wise add inside SRAM. Best practice is to fuse it with the adjacent LayerNorm or projection so the data is touched only once while it is already on-chip.',
      }
    case 'mlp_gelu':
      return {
        inputs: [{ name: 'pre-activation', loc: 'SRAM', values: meta.input_preview, color: '#0EA5E9' }],
        op: 'GELU (element-wise)',
        outputs: [{ name: 'gelu(x)', loc: 'SRAM', values: meta.output_preview, color: '#10B981' }],
        traffic: null,
        insight: 'GELU is applied element-wise on the activation unit with no DRAM traffic. Fusing it between the two MLP matmuls keeps the hidden activations on-chip, avoiding an expensive store/load of the (often 4× larger) hidden vector.',
      }
    case 'argmax':
      return {
        inputs: [{ name: 'logits', loc: 'SRAM', shape: `1×${meta.vocab_size ?? '?'}`, values: meta.top5_logits, color: '#0EA5E9' }],
        op: 'argmax reduction',
        outputs: [{ name: `next_token=${meta.next_token ?? '?'}`, loc: 'CPU', color: '#EC4899' }],
        traffic: null,
        insight: 'A reduction over the vocabulary logits to pick the highest-scoring token. Cheap compute, but the logits vector itself is vocab-sized. Sampling (top-k/top-p/temperature) would add a small sort/normalize here.',
      }
    case 'detokenize':
      return {
        inputs: [{ name: `token_id=${meta.next_token_id ?? '?'}`, loc: 'CPU', color: '#0EA5E9' }],
        op: 'ID → text',
        outputs: [{ name: 'output text', loc: 'CPU', shape: `"${meta.next_token_str ?? ''}"`, color: '#10B981' }],
        traffic: null,
        insight: 'Inverse vocabulary lookup on the CPU. Negligible cost; the generated token now feeds back as the next input, restarting the decode loop.',
      }
    default:
      return { inputs: [], op: stage ?? '?', outputs: [], traffic: null, insight: '' }
  }
}

function DataChip({ item }: { item: DataItem }) {
  const s = LOC_STYLE[item.loc]
  return (
    <div style={{
      background: s.bg, border: `1px solid ${s.border}`, borderRadius: 6,
      padding: '6px 8px', minWidth: 120, flex: '0 1 auto',
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
        <span style={{ fontSize: 11, fontWeight: 700, color: item.color }}>{item.name}</span>
        <span style={{
          fontSize: 8, padding: '1px 5px', borderRadius: 3, background: '#FFFFFF',
          border: `1px solid ${s.border}`, color: s.text, fontWeight: 700,
        }}>{item.loc}</span>
      </div>
      {item.shape && <div style={{ fontSize: 9, color: '#64748B', marginTop: 2 }}>{item.shape}</div>}
      {item.values && item.values.length > 0 && (
        <div style={{ fontSize: 9, color: '#1E293B', marginTop: 3, fontFamily: 'monospace', wordBreak: 'break-all' }}>
          [{item.values.slice(0, 6).map((v) => (typeof v === 'number' ? v.toFixed(2) : v)).join(', ')}{item.values.length > 6 ? ', …' : ''}]
        </div>
      )}
    </div>
  )
}

function DataMovementPanel({ snapshot, summary }: { snapshot: CycleSnapshot; summary: NonNullable<SimulationResult['summary']> }) {
  const lin = getLineage(snapshot, summary.config.d_model)
  if (lin.inputs.length === 0 && lin.outputs.length === 0) return null

  const bandwidth = 32 // bytes/cycle (matches backend dma model)
  const cyclesForTraffic = lin.traffic ? Math.max(1, Math.ceil(lin.traffic.bytes / bandwidth)) : 0

  return (
    <div style={{
      border: '1px solid #E2E8F0', borderRadius: 8, padding: 14, background: '#FFFFFF', marginTop: 16,
    }}>
      <div style={{ fontSize: 10, color: '#64748B', marginBottom: 10, display: 'flex', justifyContent: 'space-between' }}>
        <span>DATA MOVEMENT &amp; LINEAGE — what data is moving where</span>
        <span style={{ color: '#0369A1', fontWeight: 600 }}>{snapshot.llm_stage?.toUpperCase()} · {snapshot.phase_name}</span>
      </div>

      {/* Lineage: inputs → op → outputs */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ fontSize: 9, color: '#94A3B8', fontWeight: 600 }}>INPUTS</div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {lin.inputs.map((it, i) => <DataChip key={i} item={it} />)}
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', color: '#64748B' }}>
          <span style={{ fontSize: 18 }}>→</span>
          <div style={{
            fontSize: 10, fontWeight: 700, color: '#1E293B', background: '#F1F5F9',
            border: '1px solid #E2E8F0', borderRadius: 6, padding: '4px 8px', whiteSpace: 'nowrap',
          }}>{lin.op}</div>
          <span style={{ fontSize: 18 }}>→</span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ fontSize: 9, color: '#94A3B8', fontWeight: 600 }}>OUTPUTS</div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {lin.outputs.map((it, i) => <DataChip key={i} item={it} />)}
          </div>
        </div>
      </div>

      {/* Memory traffic stats */}
      {lin.traffic && (
        <div style={{
          marginTop: 12, display: 'flex', gap: 16, flexWrap: 'wrap',
          padding: '8px 12px', background: '#F0F9FF', border: '1px solid #BAE6FD', borderRadius: 6,
        }}>
          <Stat label="Movement" value={`${lin.traffic.from} → ${lin.traffic.to}`} />
          <Stat label="Payload" value={lin.traffic.kind} />
          <Stat label="Bytes" value={`${lin.traffic.bytes} B`} />
          <Stat label="@ 32 B/cy" value={`~${cyclesForTraffic} cycles`} />
        </div>
      )}
      {!lin.traffic && (
        <div style={{
          marginTop: 12, padding: '6px 12px', background: '#ECFDF5', border: '1px solid #A7F3D0',
          borderRadius: 6, fontSize: 10, color: '#065F46', fontWeight: 600,
        }}>
          ✓ On-chip only this cycle — no DRAM traffic (data stays in SRAM / PE registers)
        </div>
      )}

      {/* Optimization insight */}
      <div style={{
        marginTop: 12, padding: '10px 12px', background: '#FFFBEB',
        borderLeft: '3px solid #F59E0B', borderRadius: 6, fontSize: 11, color: '#78350F', lineHeight: 1.55,
      }}>
        <b style={{ color: '#B45309' }}>⚡ Optimization insight: </b>{lin.insight}
      </div>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column' }}>
      <span style={{ fontSize: 8, color: '#64748B', textTransform: 'uppercase', letterSpacing: 0.5 }}>{label}</span>
      <span style={{ fontSize: 12, fontWeight: 700, color: '#0369A1' }}>{value}</span>
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// Interactive 8x8 PE Grid
// ────────────────────────────────────────────────────────────────────────────
function PEGridPanel({
  snapshot, selectedPE, onSelectPE,
}: {
  snapshot: CycleSnapshot
  selectedPE: [number, number] | null
  onSelectPE: (pe: [number, number] | null) => void
}) {
  const peMap = useMemo(() => {
    const m: Record<string, PEState> = {}
    for (const pe of snapshot.pe_states) {
      m[`${pe.pe_id[0]},${pe.pe_id[1]}`] = pe
    }
    return m
  }, [snapshot])

  return (
    <div style={{ border: '1px solid #E2E8F0', borderRadius: 8, padding: 14, background: '#FFFFFF' }}>
      <div style={{ fontSize: 10, color: '#64748B', marginBottom: 4, display: 'flex', justifyContent: 'space-between' }}>
        <span>PE ARRAY (8x8) — click to inspect</span>
        <span>{snapshot.active_pe_count} active / {snapshot.stall_pe_count} stalled</span>
      </div>
      {/* Legend */}
      <div style={{ display: 'flex', gap: 10, marginBottom: 8, fontSize: 9, color: '#64748B' }}>
        <span><span style={{ display: 'inline-block', width: 10, height: 10, background: '#D1FAE5', border: '1px solid #10B981', borderRadius: 2, verticalAlign: 'middle', marginRight: 3 }} />MAC</span>
        <span><span style={{ display: 'inline-block', width: 10, height: 10, background: '#DBEAFE', border: '1px solid #3B82F6', borderRadius: 2, verticalAlign: 'middle', marginRight: 3 }} />LOAD</span>
        <span><span style={{ display: 'inline-block', width: 10, height: 10, background: '#FEF3C7', border: '1px solid #F59E0B', borderRadius: 2, verticalAlign: 'middle', marginRight: 3 }} />STORE</span>
        <span><span style={{ display: 'inline-block', width: 10, height: 10, background: '#FEE2E2', border: '1px solid #EF4444', borderRadius: 2, verticalAlign: 'middle', marginRight: 3 }} />RESET</span>
        <span><span style={{ display: 'inline-block', width: 10, height: 10, background: '#F8FAFC', border: '1px solid #E2E8F0', borderRadius: 2, verticalAlign: 'middle', marginRight: 3 }} />IDLE</span>
      </div>
      {/* Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: `repeat(${GRID}, 1fr)`, gap: 3 }}>
        {Array.from({ length: GRID }).map((_, r) =>
          Array.from({ length: GRID }).map((_, c) => {
            const pe = peMap[`${r},${c}`]
            if (!pe) return <div key={`${r},${c}`} />
            const { bg, border, glow } = getPEColor(pe)
            const isSelected = selectedPE?.[0] === r && selectedPE?.[1] === c
            return (
              <div
                key={`${r},${c}`}
                onClick={() => onSelectPE(isSelected ? null : [r, c])}
                title={`PE[${r},${c}] ${pe.instruction} | a=${pe.reg_a?.toFixed(4) ?? '-'} b=${pe.reg_b?.toFixed(4) ?? '-'} acc=${pe.accumulator.toFixed(4)}`}
                style={{
                  width: '100%',
                  aspectRatio: '1',
                  background: bg,
                  border: `2px solid ${isSelected ? '#1D4ED8' : border}`,
                  borderRadius: 4,
                  cursor: 'pointer',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: 8,
                  color: pe.active ? '#1E293B' : '#94A3B8',
                  boxShadow: isSelected ? '0 0 0 3px #3B82F680' : glow !== 'none' ? `0 0 6px ${glow}` : 'none',
                  transition: 'all 0.15s',
                  position: 'relative',
                  overflow: 'hidden',
                }}
              >
                <div style={{ fontWeight: 700, fontSize: 9 }}>{pe.instruction === 'IDLE' ? '' : pe.instruction}</div>
                {pe.active && pe.instruction === 'MAC' && (
                  <div style={{ fontSize: 7, marginTop: 1, color: '#059669' }}>
                    {pe.accumulator.toFixed(2)}
                  </div>
                )}
                {/* Selection indicator */}
                {isSelected && (
                  <div style={{
                    position: 'absolute', top: 1, right: 1,
                    width: 6, height: 6, borderRadius: '50%',
                    background: '#1D4ED8',
                  }} />
                )}
              </div>
            )
          })
        )}
      </div>
      {/* Row/Col labels */}
      <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 6, fontSize: 8, color: '#94A3B8' }}>
        <span>col 0</span>
        <span>PE[row, col]</span>
        <span>col 7</span>
      </div>
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// PE Detail & Computation Trace Panel
// ────────────────────────────────────────────────────────────────────────────
function PEDetailPanel({
  selectedPE, peState, snapshot, peHistory, onClose,
}: {
  selectedPE: [number, number] | null
  peState: PEState | null
  snapshot: CycleSnapshot
  peHistory: Array<{ cycle: number; pe?: PEState; stage?: string; phase: string; desc: string }>
  onClose: () => void
}) {
  if (!selectedPE || !peState) {
    return (
      <div style={{
        border: '1px solid #E2E8F0', borderRadius: 8, padding: 14, background: '#FFFFFF',
        display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
        color: '#94A3B8', fontSize: 12, minHeight: 300,
      }}>
        <div style={{ fontSize: 24, marginBottom: 8 }}>Click a PE</div>
        <div>Select any PE in the grid to see its registers, computation values, and trace history</div>
      </div>
    )
  }

  const [r, c] = selectedPE

  return (
    <div style={{
      border: '1px solid #E2E8F0', borderRadius: 8, padding: 14, background: '#FFFFFF',
      display: 'flex', flexDirection: 'column', gap: 10, overflow: 'auto', maxHeight: 500,
    }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ fontSize: 12, fontWeight: 700, color: '#1E293B' }}>
          PE[{r},{c}] — Cycle {snapshot.cycle}
        </div>
        <button onClick={onClose} style={{
          background: '#F1F5F9', border: '1px solid #E2E8F0', borderRadius: 4,
          padding: '2px 8px', cursor: 'pointer', fontSize: 10, color: '#64748B',
        }}>
          Close
        </button>
      </div>

      {/* Current State */}
      <div style={{ background: '#F8FAFC', borderRadius: 6, padding: 10, border: '1px solid #E2E8F0' }}>
        <div style={{ fontSize: 10, color: '#64748B', marginBottom: 6, fontWeight: 600 }}>CURRENT STATE</div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
          <StateBox label="Instruction" value={peState.instruction} color={peState.active ? '#10B981' : '#94A3B8'} />
          <StateBox label="Active" value={peState.active ? 'YES' : 'NO'} color={peState.active ? '#10B981' : '#EF4444'} />
          <StateBox label="Stalled" value={peState.stall ? 'YES' : 'NO'} color={peState.stall ? '#EF4444' : '#10B981'} />
          <StateBox label="Fire Count" value={String(peState.fire_count)} color="#3B82F6" />
        </div>
      </div>

      {/* Registers */}
      <div style={{ background: '#F0FDF4', borderRadius: 6, padding: 10, border: '1px solid #BBF7D0' }}>
        <div style={{ fontSize: 10, color: '#166534', marginBottom: 6, fontWeight: 600 }}>REGISTERS</div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          <RegisterRow label="reg_a (activation)" value={peState.reg_a} ready={peState.input_ready_a} color="#0EA5E9" />
          <RegisterRow label="reg_b (weight)" value={peState.reg_b} ready={peState.input_ready_b} color="#8B5CF6" />
          <div style={{
            display: 'flex', justifyContent: 'space-between', alignItems: 'center',
            padding: '6px 8px', background: '#FFFFFF', borderRadius: 4, border: '1px solid #E2E8F0',
          }}>
            <span style={{ fontSize: 10, color: '#64748B' }}>accumulator</span>
            <span style={{ fontSize: 13, fontWeight: 700, color: '#1E293B', fontFamily: 'monospace' }}>
              {peState.accumulator.toFixed(6)}
            </span>
          </div>
        </div>
      </div>

      {/* MAC Computation Visualization */}
      {peState.active && peState.instruction === 'MAC' && peState.reg_a != null && peState.reg_b != null && (
        <div style={{ background: '#FFF7ED', borderRadius: 6, padding: 10, border: '1px solid #FED7AA' }}>
          <div style={{ fontSize: 10, color: '#9A3412', marginBottom: 6, fontWeight: 600 }}>MAC COMPUTATION</div>
          <div style={{ fontSize: 11, color: '#1E293B', lineHeight: 1.8 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              <span style={{ color: '#64748B' }}>product =</span>
              <span style={{ fontWeight: 600, color: '#0EA5E9' }}>{peState.reg_a.toFixed(6)}</span>
              <span style={{ color: '#64748B' }}>x</span>
              <span style={{ fontWeight: 600, color: '#8B5CF6' }}>{peState.reg_b.toFixed(6)}</span>
              <span style={{ color: '#64748B' }}>=</span>
              <span style={{ fontWeight: 700, color: '#EA580C' }}>{(peState.reg_a * peState.reg_b).toFixed(6)}</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', marginTop: 4 }}>
              <span style={{ color: '#64748B' }}>acc_new =</span>
              <span style={{ color: '#64748B' }}>acc_prev + product =</span>
              <span style={{ fontWeight: 700, color: '#059669', fontSize: 13 }}>{peState.accumulator.toFixed(6)}</span>
            </div>
          </div>
          <div style={{
            marginTop: 8, padding: '6px 8px', background: '#FFFFFF', borderRadius: 4,
            fontSize: 9, color: '#78716C', border: '1px solid #F5F5F4',
          }}>
            This PE computes C[{r},{c}] using output-stationary dataflow.
            reg_a holds an activation value, reg_b holds a weight value.
            The product is accumulated into the local accumulator.
          </div>
        </div>
      )}

      {/* STORE visualization */}
      {peState.instruction === 'STORE' && (
        <div style={{ background: '#FFFBEB', borderRadius: 6, padding: 10, border: '1px solid #FDE68A' }}>
          <div style={{ fontSize: 10, color: '#92400E', marginBottom: 6, fontWeight: 600 }}>WRITEBACK</div>
          <div style={{ fontSize: 11, color: '#1E293B' }}>
            PE[{r},{c}] writing accumulator value <b>{peState.accumulator.toFixed(6)}</b> to SRAM output buffer at position [{r},{c}].
          </div>
        </div>
      )}

      {/* IDLE visualization */}
      {peState.instruction === 'IDLE' && (
        <div style={{ background: '#F8FAFC', borderRadius: 6, padding: 10, border: '1px solid #E2E8F0' }}>
          <div style={{ fontSize: 10, color: '#64748B', fontWeight: 600 }}>IDLE</div>
          <div style={{ fontSize: 11, color: '#94A3B8', marginTop: 4 }}>
            {snapshot.dma_active
              ? 'Waiting for DMA transfer to complete before computation can begin.'
              : 'This PE is not assigned to any tile in the current computation.'}
          </div>
        </div>
      )}

      {/* PE History / Trace */}
      <div style={{ background: '#F8FAFC', borderRadius: 6, padding: 10, border: '1px solid #E2E8F0' }}>
        <div style={{ fontSize: 10, color: '#64748B', marginBottom: 6, fontWeight: 600 }}>
          PE[{r},{c}] TRACE (last 10 cycles)
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
          {peHistory.map((h) => {
            const isCurrent = h.cycle === snapshot.cycle
            const pe = h.pe
            return (
              <div key={h.cycle} style={{
                display: 'flex', gap: 6, fontSize: 9, padding: '3px 6px',
                background: isCurrent ? '#EFF6FF' : 'transparent',
                border: isCurrent ? '1px solid #BFDBFE' : '1px solid transparent',
                borderRadius: 3,
              }}>
                <span style={{ minWidth: 36, color: isCurrent ? '#1D4ED8' : '#64748B', fontWeight: isCurrent ? 700 : 400 }}>
                  c{h.cycle}
                </span>
                <span style={{
                  minWidth: 45,
                  color: pe?.active ? '#10B981' : '#94A3B8',
                  fontWeight: pe?.active ? 600 : 400,
                }}>
                  {pe?.instruction ?? '?'}
                </span>
                <span style={{ minWidth: 70, color: '#64748B' }}>
                  {pe?.active && pe?.instruction === 'MAC'
                    ? `a=${pe.reg_a?.toFixed(3)} b=${pe.reg_b?.toFixed(3)}`
                    : ''}
                </span>
                <span style={{ color: '#475569', fontWeight: pe?.active ? 600 : 400 }}>
                  acc={pe?.accumulator.toFixed(4)}
                </span>
                <span style={{ color: '#94A3B8', marginLeft: 'auto', maxWidth: 100, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {h.stage}
                </span>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}

function StateBox({ label, value, color }: { label: string; value: string; color: string }) {
  return (
    <div style={{
      padding: '4px 8px', background: '#FFFFFF', borderRadius: 4, border: '1px solid #E2E8F0',
      display: 'flex', justifyContent: 'space-between', alignItems: 'center',
    }}>
      <span style={{ fontSize: 9, color: '#64748B' }}>{label}</span>
      <span style={{ fontSize: 11, fontWeight: 700, color }}>{value}</span>
    </div>
  )
}

function RegisterRow({ label, value, ready, color }: { label: string; value: number | null; ready: boolean; color: string }) {
  return (
    <div style={{
      display: 'flex', justifyContent: 'space-between', alignItems: 'center',
      padding: '6px 8px', background: '#FFFFFF', borderRadius: 4, border: '1px solid #E2E8F0',
    }}>
      <div>
        <span style={{ fontSize: 10, color: '#64748B' }}>{label}</span>
        <span style={{
          marginLeft: 6, fontSize: 8, padding: '1px 4px', borderRadius: 3,
          background: ready ? '#ECFDF5' : '#FEF2F2',
          color: ready ? '#059669' : '#DC2626',
        }}>
          {ready ? 'READY' : 'EMPTY'}
        </span>
      </div>
      <span style={{ fontSize: 12, fontWeight: 600, color: value != null ? color : '#CBD5E1', fontFamily: 'monospace' }}>
        {value != null ? value.toFixed(6) : 'null'}
      </span>
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// Stage detail panel (switches based on current llm_stage)
// ────────────────────────────────────────────────────────────────────────────
function StageDetail({ snapshot }: { snapshot: CycleSnapshot }) {
  const stage = snapshot.llm_stage ?? '?'
  const meta = (snapshot.llm_meta ?? {}) as Record<string, any>

  return (
    <div style={{
      border: '1px solid #E2E8F0', borderRadius: 8, padding: 14, background: '#FFFFFF',
      minHeight: 360,
    }}>
      <div style={{ fontSize: 11, color: '#64748B', marginBottom: 4 }}>
        STAGE — {stage.toUpperCase()}
        {snapshot.head_idx != null && <span style={{ marginLeft: 8 }}>head #{snapshot.head_idx}</span>}
      </div>
      <div style={{ fontSize: 13, color: '#1E293B', marginBottom: 12, fontWeight: 600 }}>
        {snapshot.description}
      </div>

      {stage === 'tokenize' && <TokenizeDetail meta={meta} />}
      {stage === 'embed' && <EmbedDetail meta={meta} />}
      {stage === 'layernorm' && <LayerNormDetail meta={meta} />}
      {(stage === 'qkv_proj' || stage === 'output_proj' ||
        stage === 'mlp_linear1' || stage === 'mlp_linear2' ||
        stage === 'output_logits') && <GEMMDetail meta={meta} stage={stage} />}
      {stage === 'kv_append' && <KVAppendDetail meta={meta} />}
      {stage === 'attention' && <AttentionDetail meta={meta} />}
      {stage === 'mlp_gelu' && <GELUDetail meta={meta} />}
      {stage === 'residual' && <ResidualDetail meta={meta} />}
      {stage === 'argmax' && <ArgmaxDetail meta={meta} />}
      {stage === 'detokenize' && <DetokenizeDetail meta={meta} />}
    </div>
  )
}

// ── Per-stage detail components ─────────────────────────────────────────────

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div style={{ display: 'flex', gap: 8, fontSize: 12, padding: '3px 0', borderBottom: '1px dashed #F1F5F9' }}>
      <div style={{ minWidth: 140, color: '#64748B' }}>{k}</div>
      <div style={{ color: '#1E293B', wordBreak: 'break-word' }}>{v}</div>
    </div>
  )
}

function Vec({ values, color = '#1E293B' }: { values: number[]; color?: string }) {
  return (
    <span style={{ color, fontFamily: 'monospace' }}>
      [{values.map((v) => v.toFixed(3)).join(', ')}]
    </span>
  )
}

function TokenizeDetail({ meta }: { meta: any }) {
  return (
    <div>
      <Row k="input text" v={`"${meta.input_text ?? ''}"`} />
      <Row k="token IDs" v={`[${(meta.token_ids ?? []).join(', ')}]`} />
      <Row k="num tokens" v={meta.n_tokens ?? '–'} />
      <Note>
        Char-level hash → ID. Control unit dispatches each token ID to the
        embedding-lookup pipeline. No PE work yet.
      </Note>
    </div>
  )
}

function EmbedDetail({ meta }: { meta: any }) {
  return (
    <div>
      <Row k="token_id" v={meta.token_id} />
      <Row k="d_model" v={meta.d_model} />
      <Row k="vocab" v={meta.vocab_size_shown ?? '–'} />
      <Row k="embedding[token_id]" v={<Vec values={meta.embedding_vector ?? []} color="#0EA5E9" />} />
      <Note>
        DMA engine performs a strided gather from the (vocab × d_model) embedding
        table in DRAM and writes a single d_model row into SRAM scratchpad.
      </Note>
    </div>
  )
}

function LayerNormDetail({ meta }: { meta: any }) {
  return (
    <div>
      <Row k="tag" v={meta.tag ?? '–'} />
      <Row k="substep" v={<b>{meta.substep}</b>} />
      {meta.mean != null && <Row k="μ (mean)" v={meta.mean} />}
      {meta.var != null && <Row k="σ² (var)" v={meta.var} />}
      {meta.inv_std != null && <Row k="1/√(σ²+ε)" v={meta.inv_std} />}
      {meta.x_preview && <Row k="x[0:8]" v={<Vec values={meta.x_preview} />} />}
      {meta.normed_preview && <Row k="x̂[0:8]" v={<Vec values={meta.normed_preview} color="#A78BFA" />} />}
      {meta.out_preview && <Row k="y[0:8]" v={<Vec values={meta.out_preview} color="#10B981" />} />}
      <Note>
        Runs on the dedicated normalization unit (not PE grid).
        Four pipelined substeps: mean → variance → normalize → scale&shift.
      </Note>
    </div>
  )
}

function GEMMDetail({ meta, stage }: { meta: any; stage: string }) {
  const tiles = meta.tiles || { m: '?', n: '?', k: '?' }
  return (
    <div>
      <Row k="label" v={meta.label ?? stage} />
      <Row k="shape" v={`(${meta.M ?? '?'}, ${meta.K ?? '?'}) × (${meta.K ?? '?'}, ${meta.N ?? '?'})`} />
      <Row k="tile grid" v={`${tiles.m} × ${tiles.n}  (K-tiles=${tiles.k})`} />
      {meta.tile_idx != null && (
        <Row k="current tile" v={`${meta.tile_idx}/${meta.tile_total}  [row=${meta.tile_row}, col=${meta.tile_col}]  shape=${(meta.tile_shape ?? []).join('×')}`} />
      )}
      {meta.k_total != null && (
        <Row k="K MACs / tile" v={`${meta.k_total} (folded into 1 visual cycle)`} />
      )}
      {meta.input_preview && <Row k="input[0:8]" v={<Vec values={meta.input_preview} color="#F97316" />} />}
      {meta.output_preview && <Row k="output[0:8]" v={<Vec values={meta.output_preview} color="#10B981" />} />}
      {meta.C_tile_preview && (
        <div style={{ marginTop: 8 }}>
          <div style={{ fontSize: 10, color: '#64748B', marginBottom: 4 }}>C tile preview (after MAC):</div>
          <div style={{ fontFamily: 'monospace', fontSize: 11 }}>
            {meta.C_tile_preview.map((row: number[], i: number) => (
              <div key={i}>[{row.map((v) => v.toFixed(3)).join(', ')}]</div>
            ))}
          </div>
        </div>
      )}
      <Note>
        GEMM tile runs on the 8×8 PE array (output-stationary dataflow).
        Each PE accumulates one C[i,j] across all K MAC operations.
      </Note>
    </div>
  )
}

function KVAppendDetail({ meta }: { meta: any }) {
  return (
    <div>
      <Row k="bytes written" v={meta.bytes_written} />
      <Row k="cache size after" v={`${meta.cache_size_after} tokens × d_model=${meta.d_model}`} />
      <Row k="K[new][0:8]" v={<Vec values={meta.k_preview ?? []} color="#EF4444" />} />
      <Row k="V[new][0:8]" v={<Vec values={meta.v_preview ?? []} color="#EF4444" />} />
      <Note>
        New K, V vectors are appended to dedicated SRAM regions.
        Memory layout: contiguous (T, d_model). Subsequent attention reads
        the full cache for the current query — KV reuse is the key to fast
        autoregressive decoding.
      </Note>
    </div>
  )
}

function AttentionDetail({ meta }: { meta: any }) {
  return (
    <div>
      <Row k="substep" v={<b>{meta.substep}</b>} />
      <Row k="head" v={`#${meta.head_idx} (d_head=${meta.d_head})`} />
      <Row k="T cached" v={meta.T_cached} />
      {meta.q_preview && <Row k="q[0:8]" v={<Vec values={meta.q_preview} color="#0EA5E9" />} />}
      {meta.scores && <Row k="QK^T scores" v={<Vec values={meta.scores} color="#F97316" />} />}
      {meta.weights && <Row k="softmax(weights)" v={<Vec values={meta.weights} color="#A78BFA" />} />}
      {meta.ctx_preview && <Row k="ctx[0:8]" v={<Vec values={meta.ctx_preview} color="#10B981" />} />}
      <Note>
        Per-head attention: 3 substeps — QK^T on PE grid, softmax on dedicated
        unit, weighted sum on PE grid.  Heads execute sequentially in this
        simulator; in real hardware they would be parallel across PE clusters.
      </Note>
    </div>
  )
}

function GELUDetail({ meta }: { meta: any }) {
  return (
    <div>
      <Row k="d_in" v={meta.d_in} />
      {meta.input_preview && <Row k="x[0:8]" v={<Vec values={meta.input_preview} />} />}
      {meta.output_preview && <Row k="gelu(x)[0:8]" v={<Vec values={meta.output_preview} color="#10B981" />} />}
      <Note>
        Activation unit applies GELU element-wise; deeply pipelined (1 elem/cycle
        after fill).  Non-linear units sit alongside the PE array and avoid
        bouncing the tensor back to DRAM.
      </Note>
    </div>
  )
}

function ResidualDetail({ meta }: { meta: any }) {
  return (
    <div>
      <Row k="tag" v={meta.tag} />
      {meta.a_preview && <Row k="a[0:8] (skip)" v={<Vec values={meta.a_preview} />} />}
      {meta.b_preview && <Row k="b[0:8] (block)" v={<Vec values={meta.b_preview} />} />}
      {meta.out_preview && <Row k="y = a + b" v={<Vec values={meta.out_preview} color="#10B981" />} />}
      <Note>
        Element-wise add on PE row 0 (lightweight; 1 cycle).
      </Note>
    </div>
  )
}

function ArgmaxDetail({ meta }: { meta: any }) {
  return (
    <div>
      <Row k="next token" v={<b style={{ color: '#0EA5E9' }}>{meta.next_token}</b>} />
      <Row k="top-5 IDs" v={`[${(meta.top5 ?? []).join(', ')}]`} />
      {meta.top5_logits && <Row k="top-5 logits" v={<Vec values={meta.top5_logits} />} />}
      <Row k="vocab size" v={meta.vocab_size} />
      <Note>
        Control unit performs an argmax reduction over the vocab logits.  In
        real LLMs this is followed by sampling (temperature, top-k, top-p).
      </Note>
    </div>
  )
}

function DetokenizeDetail({ meta }: { meta: any }) {
  return (
    <div>
      <Row k="token_id" v={meta.next_token_id} />
      <Row k="char" v={<span style={{ fontSize: 18 }}>"{meta.next_token_str}"</span>} />
      <Row k="generated so far" v={`[${(meta.generated_so_far ?? []).join(', ')}]`} />
      <Note>
        Inverse lookup; in production tokenizers this is a BPE merge.
      </Note>
    </div>
  )
}

function Note({ children }: { children: React.ReactNode }) {
  return (
    <div style={{
      marginTop: 12, fontSize: 11, color: '#475569', lineHeight: 1.5,
      background: '#F8FAFC', padding: '8px 12px', borderRadius: 6,
      borderLeft: '3px solid #94A3B8',
    }}>
      {children}
    </div>
  )
}

// ────────────────────────────────────────────────────────────────────────────
// Right column panels
// ────────────────────────────────────────────────────────────────────────────

function KVCachePanel({
  snapshot, summary,
}: { snapshot: CycleSnapshot; summary: NonNullable<SimulationResult['summary']> }) {
  const T = snapshot.kv_cache_size ?? 0
  const dm = summary.config.d_model
  const bytes = T * dm * 2 * 4 // K + V, fp32
  return (
    <div style={{ border: '1px solid #E2E8F0', borderRadius: 8, padding: 12 }}>
      <div style={{ fontSize: 10, color: '#64748B', marginBottom: 6 }}>KV-CACHE STATE</div>
      <div style={{ fontSize: 12 }}>
        <div>tokens cached: <b>{T}</b></div>
        <div>shape per stream: ({T}, {dm})</div>
        <div>bytes used: <b>{bytes}</b> B</div>
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: `repeat(${Math.max(8, T)}, 1fr)`, gap: 2, marginTop: 8 }}>
        {Array.from({ length: Math.max(8, T) }).map((_, i) => (
          <div key={i} style={{
            height: 18,
            background: i < T ? '#10B981' : '#F1F5F9',
            border: '1px solid #E2E8F0',
            borderRadius: 3,
            fontSize: 9, color: '#FFF', textAlign: 'center', lineHeight: '18px',
          }}>
            {i < T ? `K${i}` : ''}
          </div>
        ))}
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: `repeat(${Math.max(8, T)}, 1fr)`, gap: 2, marginTop: 2 }}>
        {Array.from({ length: Math.max(8, T) }).map((_, i) => (
          <div key={i} style={{
            height: 18,
            background: i < T ? '#EF4444' : '#F1F5F9',
            border: '1px solid #E2E8F0',
            borderRadius: 3,
            fontSize: 9, color: '#FFF', textAlign: 'center', lineHeight: '18px',
          }}>
            {i < T ? `V${i}` : ''}
          </div>
        ))}
      </div>
    </div>
  )
}

function DMAProgressPanel({ snapshot }: { snapshot: CycleSnapshot }) {
  if (!snapshot.dma_active) {
    return (
      <div style={{ border: '1px solid #E2E8F0', borderRadius: 8, padding: 12 }}>
        <div style={{ fontSize: 10, color: '#64748B' }}>DMA — idle</div>
      </div>
    )
  }
  const pct = Math.round((snapshot.dma_progress ?? 0) * 100)
  return (
    <div style={{ border: '1px solid #E2E8F0', borderRadius: 8, padding: 12 }}>
      <div style={{ fontSize: 10, color: '#64748B', marginBottom: 6 }}>DMA — {pct}%</div>
      <div style={{ height: 8, background: '#F1F5F9', borderRadius: 4, overflow: 'hidden' }}>
        <div style={{
          width: `${pct}%`, height: '100%',
          background: 'linear-gradient(90deg,#0EA5E9,#3B82F6)',
        }} />
      </div>
      <div style={{ marginTop: 6, fontSize: 10, color: '#475569' }}>
        {snapshot.dma_transfers?.map((t, i) => (
          <div key={i}>
            {t.source}→{t.dest}: {t.label} <span style={{ color: '#94A3B8' }}>({t.bytes}B)</span>
          </div>
        ))}
      </div>
    </div>
  )
}

function CycleMetaPanel({ snapshot }: { snapshot: CycleSnapshot }) {
  return (
    <div style={{ border: '1px solid #E2E8F0', borderRadius: 8, padding: 12, fontSize: 11 }}>
      <div style={{ fontSize: 10, color: '#64748B', marginBottom: 6 }}>CYCLE METADATA</div>
      <div>cycle: <b>{snapshot.cycle}</b></div>
      <div>phase: <b>{snapshot.phase_name}</b></div>
      <div>active PEs: {snapshot.active_pe_count} / 64</div>
      <div>stalls: {snapshot.stall_pe_count}</div>
      <div>token #{snapshot.token_idx} · KV={snapshot.kv_cache_size}</div>
    </div>
  )
}

export default LLMPipelineView
