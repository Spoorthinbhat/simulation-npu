import React, { useEffect, useRef, useState } from 'react'
import { useSimStore } from './store/simulationStore'
import HierarchicalMemoryView from './components/HierarchicalMemoryView'
import MatrixVisualization from './components/MatrixVisualization'
import Conv2DVisualization from './components/Conv2DVisualization'
import Conv2DPreprocessing from './components/Conv2DPreprocessing'
import SoftmaxUnitVisualization from './components/SoftmaxUnitVisualization'
import SoftmaxPipelineGrid from './components/SoftmaxPipelineGrid'
import ComputationPanel from './components/ComputationPanel'
import Timeline from './components/Timeline'
import DetailPanel from './components/DetailPanel'
import ControlPanel from './components/ControlPanel'
import LLMPipelineView from './components/LLMPipelineView'

export default function App() {
  const [sidebarVisible, setSidebarVisible] = useState(true)
  const [simulationStarted, setSimulationStarted] = useState(false)
  const [cpuAnimationComplete, setCpuAnimationComplete] = useState(false)
  const [showCpuPreprocessing, setShowCpuPreprocessing] = useState(true)
  const [timelinePlaying, setTimelinePlaying] = useState(false)
  const [showCompletionOverlay, setShowCompletionOverlay] = useState(false)
  const [isReplaying, setIsReplaying] = useState(false)
  const peArrayRef = useRef<HTMLDivElement>(null)
  const {
    op, viewMode, trace, currentCycle, playing, playSpeed, voiceMode,
    loading, error, simResult, selectedPE,
    setOp, setViewMode, setCurrentCycle, setPlaying, setPlaySpeed, setVoiceMode, setSelectedPE,
    runMatmul, runConv2D, runAttention, runLLM,
    stepForward, stepBack, reset,
  } = useSimStore()

  // Initialize selectedPE to [0, 0] if null (default selection)
  React.useEffect(() => {
    if (!selectedPE) {
      setSelectedPE([0, 0])
    }
  }, [selectedPE, setSelectedPE])

  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)

  // Handle CPU animation completion
  const handleCpuAnimationComplete = () => {
    setCpuAnimationComplete(true)
    if (!isReplaying) {
      setShowCompletionOverlay(true)
    } else {
      setIsReplaying(false)
      setShowCompletionOverlay(true)
    }
  }

  // Handle Replay button
  const handleReplay = () => {
    setIsReplaying(true)
    setCpuAnimationComplete(false)
    setShowCompletionOverlay(false)
    // Animation will restart automatically when cpuAnimationComplete becomes false
  }

  // Handle Play button to start NPU simulation
  const handleStartNpuSimulation = () => {
    setShowCpuPreprocessing(false)
    setShowCompletionOverlay(false)
    setSimulationStarted(true)
    setPlaying(true)
  }

  // Reset states when operation changes to conv2d
  useEffect(() => {
    if (op === 'conv2d') {
      setCpuAnimationComplete(false)
      setShowCpuPreprocessing(true)
      setShowCompletionOverlay(false)
      setIsReplaying(false)
      setTimelinePlaying(false)
    }
  }, [op])

  // Reset states when loading starts (new simulation initiated)
  useEffect(() => {
    if (loading && op === 'conv2d') {
      setCpuAnimationComplete(false)
      setShowCpuPreprocessing(true)
      setShowCompletionOverlay(false)
      setIsReplaying(false)
      setTimelinePlaying(false)
    }
  }, [loading, op])

  // Track when simulation starts
  useEffect(() => {
    if (trace.length > 0 && !simulationStarted) {
      setSimulationStarted(true)
      setShowCpuPreprocessing(true)
      setShowCompletionOverlay(false)
    }
  }, [trace.length, simulationStarted])

  // Track when timeline is playing
  useEffect(() => {
    setTimelinePlaying(playing)
    if (playing && !isReplaying) {
      setShowCpuPreprocessing(false) // Hide preprocessing when timeline plays
    }
  }, [playing, isReplaying])

  // Reset simulation started flag on reset
  useEffect(() => {
    if (trace.length === 0) {
      setSimulationStarted(false)
      setCpuAnimationComplete(false)
      setShowCpuPreprocessing(true)
      setTimelinePlaying(false)
      setShowCompletionOverlay(false)
      setIsReplaying(false)
    }
  }, [trace.length])

  useEffect(() => {
    if (intervalRef.current) clearInterval(intervalRef.current)
    // When voice mode is ON, cycle advancement is driven by narration completion
    // (handled inside LLMPipelineView), so we skip the timer-based auto-advance.
    if (playing && trace.length > 0 && !voiceMode) {
      intervalRef.current = setInterval(() => {
        useSimStore.setState((s) => {
          if (s.currentCycle >= s.trace.length - 1) {
            return { playing: false }
          }
          return { currentCycle: s.currentCycle + 1 }
        })
      }, Math.round(1000 / playSpeed))
    }
    return () => { if (intervalRef.current) clearInterval(intervalRef.current) }
  }, [playing, playSpeed, trace.length, voiceMode])

  const snapshot = trace[currentCycle] ?? null
  const selectedPEState = snapshot?.pe_states.find(
    (p) => selectedPE && p.pe_id[0] === selectedPE[0] && p.pe_id[1] === selectedPE[1]
  ) ?? null

  return (
    <div style={{ minHeight: '100vh', backgroundColor: '#F8FAFC', color: '#1E293B', fontFamily: 'Inter, sans-serif' }}>
      {/* Top bar */}
      <div style={{
        borderBottom: '1px solid #E2E8F0', padding: '10px 20px',
        display: 'flex', alignItems: 'center', gap: '12px',
        background: '#FFFFFF', position: 'sticky', top: 0, zIndex: 100,
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <div style={{ width: 28, height: 28, background: 'linear-gradient(135deg,#1D4ED8,#0EA5E9)', borderRadius: '6px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <span style={{ fontSize: '12px', fontWeight: 700, color: '#fff', fontFamily: 'monospace' }}>N</span>
          </div>
          <span style={{ fontSize: '14px', fontWeight: 700, color: '#1E293B', letterSpacing: '-0.01em' }}>Intel NPU Visualizer</span>
        </div>
        <span style={{ fontSize: '10px', color: '#64748B', fontFamily: 'monospace', padding: '2px 8px', background: '#F1F5F9', borderRadius: '4px' }}>
          Cycle-Accurate · Dataflow Model · 8×8 PE Array
        </span>
        {snapshot && (
          <span style={{ marginLeft: 'auto', fontSize: '11px', fontFamily: 'monospace', color: '#64748B' }}>
            {snapshot.active_pe_count} active · {snapshot.stall_pe_count} stalled · phase: {snapshot.phase}
          </span>
        )}
      </div>

      {/* Main layout */}
      <div style={{ display: 'flex', gap: '12px', padding: '12px', alignItems: 'flex-start', flexWrap: 'wrap' }}>
        {/* Left: Controls + Timeline */}
        {sidebarVisible && (
          <div style={{ width: '280px', flexShrink: 0, display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <ControlPanel
              op={op}
              viewMode={viewMode}
              loading={loading}
              onOpChange={setOp}
              onViewModeChange={setViewMode}
              onRunMatmul={(A, B) => runMatmul({ A, B })}
              onRunConv2D={() => runConv2D()}
              onRunAttention={() => runAttention()}
              onRunLLM={() => runLLM()}
              simResult={simResult}
              error={error}
            />
            {/* Timeline moved here */}
            {trace.length > 0 && (
              <Timeline
                trace={trace}
                currentCycle={currentCycle}
                playing={playing}
                playSpeed={playSpeed}
                onCycleChange={setCurrentCycle}
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
                onStepForward={stepForward}
                onStepBack={stepBack}
                onSpeedChange={setPlaySpeed}
                onReset={reset}
                cpuAnimationRunning={op === 'conv2d' && !!simResult && !cpuAnimationComplete}
                speedLocked={voiceMode}
              />
            )}
          </div>
        )}

        {/* Sidebar toggle button */}
        <button
          onClick={() => setSidebarVisible(!sidebarVisible)}
          style={{
            position: 'fixed',
            left: sidebarVisible ? '292px' : '12px',
            top: '70px',
            zIndex: 50,
            padding: '8px 12px',
            background: '#FFFFFF',
            border: '1px solid #E2E8F0',
            borderRadius: '6px',
            color: '#64748B',
            cursor: 'pointer',
            fontSize: '12px',
            fontFamily: 'monospace',
            boxShadow: '0 2px 4px rgba(0,0,0,0.1)',
          }}
        >
          {sidebarVisible ? '◀ Hide' : '▶ Show'}
        </button>

        {/* Center content */}
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '12px', minWidth: 0 }}>
          {/* ── LLM Mode: full-width pipeline view ────────────────────────── */}
          {op === 'llm' ? (
            <>
              {trace.length === 0 && !loading ? (
                <div style={{
                  background: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: '8px',
                  padding: '60px 0', textAlign: 'center', color: '#94A3B8', fontFamily: 'monospace', fontSize: '13px',
                }}>
                  Select <strong style={{ color: '#1D4ED8' }}>LLM</strong> and click <strong style={{ color: '#10B981' }}>Run Simulation</strong> to see the full transformer pipeline
                </div>
              ) : loading ? (
                <div style={{
                  background: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: '8px',
                  padding: '60px 0', textAlign: 'center', color: '#94A3B8', fontFamily: 'monospace', fontSize: '13px',
                }}>
                  Running LLM pipeline simulation ({'>'}600 cycles)…
                </div>
              ) : (
                <LLMPipelineView
                  snapshot={snapshot}
                  trace={trace}
                  simResult={simResult}
                  onJump={setCurrentCycle}
                />
              )}
            </>
          ) : (
            <>
              {/* Conv2D Preprocessing - show when simResult is available and not playing NPU simulation */}
              {op === 'conv2d' && simResult && !timelinePlaying && showCpuPreprocessing && (
                <Conv2DPreprocessing
                  im2colMatrix={simResult.im2col_matrix}
                  weightsMatrix={simResult.weights_matrix}
                  onAnimationComplete={handleCpuAnimationComplete}
                  isReplaying={isReplaying}
                  onReplay={handleReplay}
                  onStartNpu={handleStartNpuSimulation}
                  showCompletionOverlay={showCompletionOverlay}
                />
              )}

              {/* Toggle for CPU preprocessing during NPU simulation */}
              {op === 'conv2d' && simResult && cpuAnimationComplete && timelinePlaying && (
                <div style={{
                  padding: '8px 12px',
                  background: '#F8FAFC',
                  borderRadius: '6px',
                  border: '1px solid #E2E8F0',
                  marginBottom: '12px',
                }}>
                  <button
                    onClick={() => setShowCpuPreprocessing(!showCpuPreprocessing)}
                    style={{
                      padding: '4px 8px',
                      background: showCpuPreprocessing ? '#3B82F6' : '#64748B',
                      color: '#FFFFFF',
                      border: 'none',
                      borderRadius: '4px',
                      fontSize: '8px',
                      cursor: 'pointer',
                    }}
                  >
                    {showCpuPreprocessing ? 'Hide CPU Preprocessing (im2col)' : 'Show CPU Preprocessing (im2col)'}
                  </button>
                </div>
              )}

              {/* Show CPU preprocessing if toggle is on during NPU simulation */}
              {op === 'conv2d' && simResult && cpuAnimationComplete && timelinePlaying && showCpuPreprocessing && (
                <Conv2DPreprocessing
                  im2colMatrix={simResult.im2col_matrix}
                  weightsMatrix={simResult.weights_matrix}
                  onAnimationComplete={handleCpuAnimationComplete}
                  isReplaying={isReplaying}
                  onReplay={handleReplay}
                  onStartNpu={handleStartNpuSimulation}
                  showCompletionOverlay={false}
                />
              )}

              {/* DRAM to SRAM Data Movement Animation - during load phase */}
              {op === 'conv2d' && snapshot && snapshot.phase === 'load' && (
                <div style={{
                  padding: '16px',
                  background: '#FFFFFF',
                  border: '1px solid #E2E8F0',
                  borderRadius: '8px',
                }}>
                  <div style={{ fontSize: '10px', fontWeight: 600, color: '#64748B', marginBottom: '8px' }}>
                    Data Loading: DRAM to SRAM
                  </div>

                  <div style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '12px',
                    padding: '12px',
                    background: '#F8FAFC',
                    borderRadius: '6px',
                    marginBottom: '8px',
                  }}>
                    {/* DRAM */}
                    <div style={{
                      padding: '8px 12px',
                      background: '#FEE2E2',
                      border: '2px solid #F87171',
                      borderRadius: '4px',
                      fontSize: '10px',
                      fontWeight: 600,
                      color: '#991B1B',
                      minWidth: '60px',
                      textAlign: 'center',
                    }}>
                      DRAM
                    </div>

                    {/* Animated Arrow */}
                    <div style={{
                      flex: 1,
                      height: '4px',
                      background: '#E2E8F0',
                      borderRadius: '2px',
                      position: 'relative',
                      overflow: 'hidden',
                    }}>
                      <div style={{
                        height: '100%',
                        background: 'linear-gradient(90deg, #3B82F6, #0EA5E9)',
                        width: `${(snapshot.dma_progress || 0) * 100}%`,
                        transition: 'width 0.3s ease',
                        borderRadius: '2px',
                        boxShadow: '0 0 8px rgba(59, 130, 246, 0.6)',
                      }} />
                    </div>

                    {/* SRAM */}
                    <div style={{
                      padding: '8px 12px',
                      background: '#ECFDF5',
                      border: '2px solid #10B981',
                      borderRadius: '4px',
                      fontSize: '10px',
                      fontWeight: 600,
                      color: '#065F46',
                      minWidth: '60px',
                      textAlign: 'center',
                    }}>
                      SRAM
                    </div>
                  </div>

                  {/* Loading Details */}
                  <div style={{
                    fontSize: '9px',
                    color: '#64748B',
                    padding: '8px',
                    background: '#F1F5F9',
                    borderRadius: '4px',
                  }}>
                    <div>Input: 3x3x3 tensor</div>
                    <div>Weights: 2x3x2x2 tensor</div>
                    <div>Progress: {Math.round((snapshot.dma_progress || 0) * 100)}%</div>
                  </div>
                </div>
              )}

              {/* Softmax Unit Visualization - during softmax phase */}
              {snapshot && snapshot.attention_phase === 'softmax' && (
                <SoftmaxUnitVisualization snapshot={snapshot} />
              )}

              {/* Softmax Pipeline Grid - parallel execution view */}
              {snapshot && snapshot.attention_phase === 'softmax' && (
                <SoftmaxPipelineGrid
                  softmaxRow={snapshot.softmax_row ?? 0}
                  softmaxSubstep={snapshot.softmax_substep ?? 0}
                  totalRows={4}
                  currentCycle={snapshot.softmax_cycle ?? 1}
                  activeCells={snapshot.softmax_active_cells}
                />
              )}


              {/* PE Grid area */}
              <div ref={peArrayRef} style={{
                background: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: '8px',
                padding: '16px', display: 'flex', flexDirection: 'column', gap: '12px',
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontSize: '11px', color: '#64748B', fontFamily: 'monospace', fontWeight: 600, letterSpacing: '0.05em' }}>
                    {op === 'conv2d' && cpuAnimationComplete ? 'PE ARRAY  —  INTEL NPU DATAFLOW' : 'PE ARRAY  —  INTEL NPU DATAFLOW'}
                  </span>
                  {op === 'conv2d' && cpuAnimationComplete && !simulationStarted && (
                    <span style={{ fontSize: '9px', color: '#10B981', fontFamily: 'monospace', fontWeight: 600 }}>
                      Step 2: NPU Compute Pipeline
                    </span>
                  )}
                  {snapshot && (
                    <span style={{ fontSize: '10px', fontFamily: 'monospace', color: '#94A3B8' }}>
                      {snapshot.operation.toUpperCase()}
                      {snapshot.k_step !== null ? ` · k=${snapshot.k_step}` : ''}
                      {snapshot.attention_phase ? ` · ${snapshot.attention_phase}` : ''}
                    </span>
                  )}
                </div>

                {trace.length === 0 && !loading ? (
                  <div style={{ textAlign: 'center', padding: '60px 0', color: '#94A3B8', fontFamily: 'monospace', fontSize: '13px' }}>
                    Select an operation and click <strong style={{ color: '#10B981' }}>Run Simulation</strong>
                  </div>
                ) : loading ? (
                  <div style={{ textAlign: 'center', padding: '60px 0', color: '#94A3B8', fontFamily: 'monospace', fontSize: '13px' }}>
                    Running cycle-accurate simulation...
                  </div>
                ) : (
                  <div style={{ overflowX: 'auto', paddingBottom: '32px', flex: 1 }}>
                    <HierarchicalMemoryView
                      snapshot={snapshot}
                      selectedPE={selectedPE}
                      viewMode={viewMode}
                      onSelectPE={setSelectedPE}
                    />
                  </div>
                )}
              </div>
            </>
          )}
        </div>

        {/* Right column: Matrices + Computation + Detail (hidden in LLM mode) */}
        {op !== 'llm' && (
          <div style={{ width: '320px', flexShrink: 0, display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {op === 'conv2d' ? (
              <Conv2DVisualization
                snapshot={snapshot}
                stride={1}
                padding={0}
                patchSequence={simResult?.patch_sequence}
                im2colMatrix={simResult?.im2col_matrix}
                weightsMatrix={simResult?.weights_matrix}
                selectedPE={selectedPE}
              />
            ) : (
              <MatrixVisualization
                snapshot={snapshot}
                matrixA={simResult?.A ?? []}
                matrixB={simResult?.B ?? []}
                matrixC={simResult?.expected_output ?? []}
                selectedPE={selectedPE}
              />
            )}
            <ComputationPanel
              snapshot={snapshot}
              selectedPE={selectedPEState}
              matrixA={simResult?.A ?? []}
              matrixB={simResult?.B ?? []}
            />
            <DetailPanel
              pe={selectedPEState}
              snapshot={snapshot}
              onClose={() => setSelectedPE(null)}
            />
          </div>
        )}
      </div>
    </div>
  )
}
