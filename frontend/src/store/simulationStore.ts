import { create } from 'zustand'
import axios from 'axios'
import type { CycleSnapshot, SimulationResult, MatmulRequest, Conv2DRequest, AttentionRequest, LLMRequest } from '../types/simulation'

export type OpType = 'matmul' | 'conv2d' | 'attention' | 'llm'
export type ViewMode = 'beginner' | 'intermediate' | 'advanced'

interface SimulationState {
  op: OpType
  viewMode: ViewMode
  trace: CycleSnapshot[]
  currentCycle: number
  playing: boolean
  playSpeed: number
  voiceMode: boolean
  loading: boolean
  error: string | null
  simResult: SimulationResult | null
  selectedPE: [number, number] | null

  setOp: (op: OpType) => void
  setViewMode: (mode: ViewMode) => void
  setCurrentCycle: (cycle: number) => void
  setPlaying: (playing: boolean) => void
  setPlaySpeed: (speed: number) => void
  setVoiceMode: (voiceMode: boolean) => void
  setSelectedPE: (pe: [number, number] | null) => void

  runMatmul: (req?: MatmulRequest) => Promise<void>
  runConv2D: (req?: Conv2DRequest) => Promise<void>
  runAttention: (req?: AttentionRequest) => Promise<void>
  runLLM: (req?: LLMRequest) => Promise<void>

  stepForward: () => void
  stepBack: () => void
  reset: () => void
}

const BASE = '/api'

export const useSimStore = create<SimulationState>((set, get) => ({
  op: 'matmul',
  viewMode: 'advanced',
  trace: [],
  currentCycle: 0,
  playing: false,
  playSpeed: 1,
  voiceMode: false,
  loading: false,
  error: null,
  simResult: null,
  selectedPE: null,

  setOp: (op) => set({ op }),
  setViewMode: (viewMode) => set({ viewMode }),
  setCurrentCycle: (currentCycle) => set({ currentCycle }),
  setPlaying: (playing) => set({ playing }),
  setPlaySpeed: (playSpeed) => set({ playSpeed }),
  setVoiceMode: (voiceMode) => set({ voiceMode }),
  setSelectedPE: (selectedPE) => set({ selectedPE }),

  stepForward: () => {
    const { currentCycle, trace } = get()
    if (currentCycle < trace.length - 1) {
      set({ currentCycle: currentCycle + 1 })
    }
  },

  stepBack: () => {
    const { currentCycle } = get()
    if (currentCycle > 0) {
      set({ currentCycle: currentCycle - 1 })
    }
  },

  reset: () => set({ currentCycle: 0, playing: false }),

  runMatmul: async (req) => {
    set({ loading: true, error: null, playing: false, currentCycle: 0, selectedPE: null })
    try {
      const { data } = await axios.post<SimulationResult>(`${BASE}/simulate/matmul`, req ?? {})
      const traceResp = await axios.get<{ trace: CycleSnapshot[] }>(`${BASE}/simulation/${data.simulation_id}`)
      set({ trace: traceResp.data.trace, simResult: data, loading: false })
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Unknown error'
      set({ error: msg, loading: false })
    }
  },

  runConv2D: async (req) => {
    set({ loading: true, error: null, playing: false, currentCycle: 0, selectedPE: null })
    try {
      // Default conv2d data if not provided
      const defaultReq = req ?? {
        input_data: [
          [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
          [[10, 11, 12], [13, 14, 15], [16, 17, 18]],
          [[19, 20, 21], [22, 23, 24], [25, 26, 27]]
        ],
        weights: [
          [[[1, 0], [0, 1]], [[-1, 0], [0, -1]], [[0.5, 0.5], [0.5, 0.5]]],
          [[[0, 1], [1, 0]], [[0, -1], [-1, 0]], [[0.5, -0.5], [-0.5, 0.5]]]
        ],
        stride: 1,
        padding: 0
      }
      const { data } = await axios.post<SimulationResult>(`${BASE}/simulate/conv2d`, defaultReq)
      const traceResp = await axios.get<{ trace: CycleSnapshot[] }>(`${BASE}/simulation/${data.simulation_id}`)
      set({ trace: traceResp.data.trace, simResult: data, loading: false })
    } catch (e: unknown) {
      let msg = 'Unknown error'
      if (axios.isAxiosError(e) && e.response?.data) {
        msg = typeof e.response.data === 'string' ? e.response.data : JSON.stringify(e.response.data)
      } else if (e instanceof Error) {
        msg = e.message
      }
      set({ error: msg, loading: false })
    }
  },

  runAttention: async (req) => {
    set({ loading: true, error: null, playing: false, currentCycle: 0, selectedPE: null })
    try {
      const { data } = await axios.post<SimulationResult>(`${BASE}/simulate/attention`, req ?? {})
      const traceResp = await axios.get<{ trace: CycleSnapshot[] }>(`${BASE}/simulation/${data.simulation_id}`)
      set({ trace: traceResp.data.trace, simResult: data, loading: false })
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Unknown error'
      set({ error: msg, loading: false })
    }
  },

  runLLM: async (req) => {
    set({ loading: true, error: null, playing: false, currentCycle: 0, selectedPE: null })
    try {
      const body: LLMRequest = {
        text: 'Hi',
        max_new_tokens: 2,
        d_model: 32,
        n_heads: 4,
        mlp_hidden: 64,
        vocab_size: 64,
        ...(req ?? {}),
      }
      const { data } = await axios.post<SimulationResult>(`${BASE}/simulate/llm`, body)
      const traceResp = await axios.get<{ trace: CycleSnapshot[] }>(`${BASE}/simulation/${data.simulation_id}`)
      set({ trace: traceResp.data.trace, simResult: data, loading: false })
    } catch (e: unknown) {
      let msg = 'Unknown error'
      if (axios.isAxiosError(e) && e.response?.data) {
        msg = typeof e.response.data === 'string' ? e.response.data : JSON.stringify(e.response.data)
      } else if (e instanceof Error) {
        msg = e.message
      }
      set({ error: msg, loading: false })
    }
  },
}))
