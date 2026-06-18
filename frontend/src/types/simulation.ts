export type Instruction = 'MAC' | 'STORE' | 'RESET' | 'IDLE' | 'LOAD_A' | 'LOAD_B'

export interface PEState {
  pe_id: [number, number]
  accumulator: number
  reg_a: number | null
  reg_b: number | null
  input_ready_a: boolean
  input_ready_b: boolean
  active: boolean
  stall: boolean
  instruction: Instruction
  cycle: number
  fire_count: number
}

export interface InterconnectFlow {
  src_type: 'sram_a' | 'sram_b' | 'pe'
  src: [number, number]
  dst: [number, number] | 'sram_out'
  value: number | null
  flow_type: 'activation' | 'weight' | 'partial_sum'
}

export interface BufferSnapshot {
  name: string
  shape: number[]
  data: number[][]
  occupied_bytes: number
  total_bytes: number
  utilization: number
  last_access_cycle: number
}

export type Phase =
  | 'load'
  | 'compute'
  | 'writeback'
  | 'store'
  | 'softmax'
  | 'idle'

export interface DMATransfer {
  source: 'DRAM' | 'SRAM'
  dest: 'SRAM' | 'DRAM'
  buffer_name: string
  bytes: number
  label: string
}

export interface SRAMBufferState {
  shape: number[]
  occupancy: number
  total_occupied?: number
}

export interface CycleSnapshot {
  cycle: number
  phase: Phase
  phase_name: string
  operation: 'matmul' | 'conv2d' | 'attention' | 'llm'
  description: string
  pe_states: PEState[]
  buffers: Record<string, BufferSnapshot>
  dma_active: boolean
  dma_progress: number
  dma_transfers: DMATransfer[]
  sram_state: Record<string, SRAMBufferState>
  interconnect_flows: InterconnectFlow[]
  active_pe_count: number
  stall_pe_count: number
  k_step: number | null
  // New fields for granular execution
  action_type?: 'dma_load' | 'route_a' | 'route_b' | 'mac' | 'writeback' | 'dma_store'
  active_pe?: [number, number]
  current_i?: number
  current_j?: number
  partial_sum?: boolean
  final_output?: boolean
  // Existing extra fields
  attention_phase?: 'QK_T' | 'softmax' | 'SV'
  softmax_row?: number
  softmax_substep?: number
  softmax_cycle?: number
  softmax_active_cells?: Array<{row: number, step: number}>
  softmax_values?: number[]
  softmax_input_values?: number[]
  softmax_max_value?: number
  softmax_minus_max?: number[]
  softmax_exp_values?: number[]
  softmax_sum_value?: number
  softmax_normalized?: number[]
  softmax_unit_active?: boolean
  // LLM pipeline fields
  llm_stage?:
    | 'tokenize' | 'embed' | 'layernorm'
    | 'qkv_proj' | 'kv_append' | 'attention'
    | 'output_proj' | 'residual'
    | 'mlp_linear1' | 'mlp_gelu' | 'mlp_linear2'
    | 'output_logits' | 'argmax' | 'detokenize'
  layer_idx?: number
  token_idx?: number
  head_idx?: number | null
  kv_cache_size?: number
  llm_meta?: Record<string, any>
  conv2d_meta?: {
    input_shape: number[]
    weight_shape: number[]
    output_shape: number[]
    kernel_size: number[]
    stride: number
    padding: number
  }
}

export interface SimulationResult {
  simulation_id: string
  total_cycles: number
  op: string
  trace: CycleSnapshot[]
  A?: number[][]
  B?: number[][]
  expected_output?: number[][]
  shape?: { M: number; K: number; N: number }
  patch_sequence?: Array<{
    position: [number, number]
    im2col_row: number
    values: number[][][]
    channels: number
    kernel_size: [number, number]
  }>
  im2col_matrix?: number[][]
  weights_matrix?: number[][]
  // LLM
  summary?: {
    config: {
      d_model: number
      n_heads: number
      d_head: number
      mlp_hidden: number
      vocab_size: number
      max_new_tokens: number
      grid_size: number
    }
    prompt_text: string
    prompt_token_ids: number[]
    prompt_fed_ids: number[]
    generated_ids: number[]
    generated_text: string
    stage_counts: Record<string, number>
    total_cycles: number
  }
}

export interface LLMRequest {
  text?: string
  max_new_tokens?: number
  d_model?: number
  n_heads?: number
  mlp_hidden?: number
  vocab_size?: number
}

export interface MatmulRequest {
  A?: number[][]
  B?: number[][]
}

export interface Conv2DRequest {
  input_data?: number[][][]
  weights?: number[][][][]
  stride?: number
  padding?: number
}

export interface AttentionRequest {
  Q?: number[][]
  K?: number[][]
  V?: number[][]
}
