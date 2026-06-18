from __future__ import annotations
import uuid
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Optional

from .pe import ProcessingElement, PEState
from .memory import GlobalBuffer, DMAEngine
from .ops.matmul import generate_matmul_schedule
from .ops.conv2d import generate_conv2d_schedule
from .ops.attention import generate_attention_schedule
from .ops.llm_pipeline import generate_llm_schedule


@dataclass
class CycleSnapshot:
    cycle: int
    phase: str
    phase_name: str
    operation: str
    description: str
    pe_states: list[PEState]
    buffers: dict[str, Any]
    dma_active: bool
    dma_progress: float
    dma_transfers: list[dict] = field(default_factory=list)
    sram_state: dict[str, dict] = field(default_factory=dict)
    interconnect_flows: list[dict] = field(default_factory=list)
    active_pe_count: int = 0
    stall_pe_count: int = 0
    k_step: Optional[int] = None
    extra: dict = field(default_factory=dict)
    # New fields for granular execution
    action_type: Optional[str] = None
    active_pe: Optional[list[int]] = None
    current_i: Optional[int] = None
    current_j: Optional[int] = None
    partial_sum: bool = False
    final_output: bool = False

    def to_dict(self) -> dict:
        return {
            "cycle": self.cycle,
            "phase": self.phase,
            "phase_name": self.phase_name,
            "operation": self.operation,
            "description": self.description,
            "pe_states": [p.to_dict() for p in self.pe_states],
            "buffers": self.buffers,
            "dma_active": self.dma_active,
            "dma_progress": self.dma_progress,
            "dma_transfers": self.dma_transfers,
            "sram_state": self.sram_state,
            "interconnect_flows": self.interconnect_flows,
            "active_pe_count": self.active_pe_count,
            "stall_pe_count": self.stall_pe_count,
            "k_step": self.k_step,
            "action_type": self.action_type,
            "active_pe": self.active_pe,
            "current_i": self.current_i,
            "current_j": self.current_j,
            "partial_sum": self.partial_sum,
            "final_output": self.final_output,
            **self.extra,
        }


class CycleSimulator:
    """
    Intel NPU dataflow cycle-accurate simulator.

    Executes a pre-computed operation schedule cycle-by-cycle,
    applying instructions to the PE grid and recording full state snapshots.
    """

    GRID_SIZE = 8

    def __init__(self):
        self._reset()

    def _reset(self) -> None:
        self.grid: list[list[ProcessingElement]] = [
            [ProcessingElement(r, c) for c in range(self.GRID_SIZE)]
            for r in range(self.GRID_SIZE)
        ]
        self.buffer = GlobalBuffer(capacity_kb=256)
        self.dma = DMAEngine(bandwidth_bytes_per_cycle=32)
        self.snapshots: list[CycleSnapshot] = []
        self.cycle: int = 0

    # ── Public API ─────────────────────────────────────────────────────────

    def run_matmul(
        self, A: np.ndarray, B: np.ndarray
    ) -> tuple[str, list[dict]]:
        self._reset()
        M, K = A.shape
        _, N = B.shape
        self.buffer.load_tile("A", A, 0)
        self.buffer.load_tile("B", B, 0)

        schedule = generate_matmul_schedule(A, B, self.GRID_SIZE)
        self._execute_schedule(schedule, "matmul", M, N, A, B)
        return self._finalise()

    def run_conv2d(
        self,
        input_: np.ndarray,
        weights: np.ndarray,
        stride: int = 1,
        padding: int = 0,
    ) -> tuple[str, list[dict]]:
        self._reset()
        self.buffer.load_tile("input", input_, 0)
        self.buffer.load_tile("weights", weights, 0)

        schedule = generate_conv2d_schedule(
            input_, weights, stride, padding, self.GRID_SIZE
        )
        C_out = weights.shape[0]
        H_out = (input_.shape[1] + 2 * padding - weights.shape[2]) // stride + 1
        W_out = (input_.shape[2] + 2 * padding - weights.shape[3]) // stride + 1
        M = min(C_out, self.GRID_SIZE)
        N = min(H_out * W_out, self.GRID_SIZE)
        self._execute_schedule(schedule, "conv2d", M, N, None, None)
        return self._finalise()

    def run_attention(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
    ) -> tuple[str, list[dict]]:
        self._reset()
        self.buffer.load_tile("Q", Q, 0)
        self.buffer.load_tile("K", K, 0)
        self.buffer.load_tile("V", V, 0)

        schedule = generate_attention_schedule(Q, K, V, self.GRID_SIZE)
        seq = min(Q.shape[0], self.GRID_SIZE)
        self._execute_schedule(schedule, "attention", seq, seq, None, None)
        return self._finalise()

    def run_llm(
        self,
        text: str,
        max_new_tokens: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        mlp_hidden: int = 256,
        vocab_size: int = 256,
    ) -> tuple[str, list[dict], dict]:
        """
        Run a full LLM forward pass (1 transformer layer, autoregressive
        decoding) and return (sim_id, trace, summary).
        """
        self._reset()
        schedule, summary = generate_llm_schedule(
            text,
            max_new_tokens=max_new_tokens,
            d_model=d_model,
            n_heads=n_heads,
            mlp_hidden=mlp_hidden,
            vocab_size=vocab_size,
            grid_size=self.GRID_SIZE,
        )
        # Use grid-size as M,N hint for writeback-shape allocations.
        self._execute_schedule(schedule, "llm", self.GRID_SIZE, self.GRID_SIZE, None, None)
        sim_id, trace = self._finalise()
        return sim_id, trace, summary

    # ── Internal schedule execution ────────────────────────────────────────

    def _execute_schedule(
        self,
        schedule: list[dict],
        op: str,
        M: int,
        N: int,
        A: Optional[np.ndarray],
        B: Optional[np.ndarray],
    ) -> None:
        for step in schedule:
            snapshot = self._execute_cycle(step, op, M, N, A, B)
            self.snapshots.append(snapshot)

    def _execute_cycle(
        self,
        step: dict,
        op: str,
        M: int,
        N: int,
        A: Optional[np.ndarray],
        B: Optional[np.ndarray],
    ) -> CycleSnapshot:
        pe_instructions: dict = step.get("pe_instructions", {})

        # Apply instructions to PEs simultaneously (lock-step for DMA/writeback phases;
        # data-driven fire for compute phase)
        for r in range(self.GRID_SIZE):
            for c in range(self.GRID_SIZE):
                key = (r, c)
                if key in pe_instructions:
                    instr_data = pe_instructions[key]
                    self.grid[r][c].tick(
                        input_a=instr_data.get("reg_a"),
                        input_b=instr_data.get("reg_b"),
                        instruction=instr_data["instruction"],
                    )
                else:
                    self.grid[r][c].tick(None, None, "IDLE")

        # After writeback, materialise output tile in SRAM
        if step["phase"] == "writeback":
            out = np.zeros((M, N), dtype=np.float32)
            for i in range(M):
                for j in range(N):
                    out[i, j] = self.grid[i][j].accumulator
            self.buffer.write_tile("output", out, self.cycle)

            # Reset PE accumulators for next tile
            for i in range(M):
                for j in range(N):
                    self.grid[i][j].reset_accumulator()

        # Collect PE states
        pe_states: list[PEState] = []
        active_count = 0
        stall_count = 0
        for r in range(self.GRID_SIZE):
            for c in range(self.GRID_SIZE):
                s = self.grid[r][c].state()
                pe_states.append(s)
                if s.active:
                    active_count += 1
                if s.stall:
                    stall_count += 1

        # SRAM buffer snapshots
        buffers = self.buffer.snapshot_all(self.cycle)
        total_occupied = self.buffer.occupied_bytes()

        # Build SRAM state for hierarchical view
        sram_state = {}
        for name in ["A_tile", "B_tile", "output_tile"]:
            if name in self.buffer.tiles:
                tile = self.buffer.tiles[name]
                sram_state[name] = {
                    "shape": list(tile.shape),
                    "occupancy": tile.nbytes,
                    "total_occupied": total_occupied,
                }

        # Build DMA transfers from step
        dma_transfers = []
        if step.get("dma_active"):
            for transfer in step.get("dma_transfers", []):
                dma_transfers.append({
                    "source": transfer.get("source", "DRAM"),
                    "dest": transfer.get("dest", "SRAM"),
                    "buffer_name": transfer.get("buffer_name", "unknown"),
                    "bytes": transfer.get("bytes", 0),
                    "label": transfer.get("label", "")
                })

        # Phase name mapping
        phase_names = {
            "load": "DMA Load",
            "compute": "Compute",
            "writeback": "Writeback",
            "store": "DMA Store"
        }
        phase_name = phase_names.get(step["phase"], step["phase"])

        # Extra metadata per op
        extra: dict = {}
        if "attention_phase" in step:
            extra["attention_phase"] = step["attention_phase"]
        if "softmax_row" in step:
            extra["softmax_row"] = step["softmax_row"]
            extra["softmax_substep"] = step.get("softmax_substep")
            extra["softmax_cycle"] = step.get("softmax_cycle")
            extra["softmax_active_cells"] = step.get("softmax_active_cells")
            extra["softmax_values"] = step.get("softmax_values", [])
            extra["softmax_input_values"] = step.get("softmax_input_values")
            extra["softmax_max_value"] = step.get("softmax_max_value")
            extra["softmax_minus_max"] = step.get("softmax_minus_max")
            extra["softmax_exp_values"] = step.get("softmax_exp_values")
            extra["softmax_sum_value"] = step.get("softmax_sum_value")
            extra["softmax_normalized"] = step.get("softmax_normalized")
            extra["softmax_unit_active"] = step.get("softmax_unit_active")
        if "conv2d_meta" in step:
            extra["conv2d_meta"] = step["conv2d_meta"]

        # LLM-pipeline metadata
        if "llm_stage" in step:
            extra["llm_stage"] = step.get("llm_stage")
            extra["layer_idx"] = step.get("layer_idx")
            extra["token_idx"] = step.get("token_idx")
            extra["head_idx"] = step.get("head_idx")
            extra["kv_cache_size"] = step.get("kv_cache_size")
            extra["llm_meta"] = step.get("llm_meta", {})
        
        # Store PE instructions for frontend visualization (convert tuple keys to strings for JSON serialization)
        if step.get("pe_instructions"):
            pe_instructions_str = {}
            for key, value in step["pe_instructions"].items():
                if isinstance(key, tuple):
                    pe_instructions_str[f"{key[0]},{key[1]}"] = value
                else:
                    pe_instructions_str[str(key)] = value
            extra["pe_instructions"] = pe_instructions_str

        snapshot = CycleSnapshot(
            cycle=self.cycle,
            phase=step["phase"],
            phase_name=phase_name,
            operation=op,
            description=step.get("description", ""),
            pe_states=pe_states,
            buffers=buffers,
            dma_active=step.get("dma_active", False),
            dma_progress=step.get("dma_progress", 1.0),
            dma_transfers=dma_transfers,
            sram_state=sram_state,
            interconnect_flows=step.get("interconnect_flows", []),
            active_pe_count=active_count,
            stall_pe_count=stall_count,
            k_step=step.get("k_step"),
            action_type=step.get("action_type"),
            active_pe=step.get("active_pe"),
            current_i=step.get("current_i"),
            current_j=step.get("current_j"),
            partial_sum=step.get("partial_sum", False),
            final_output=step.get("final_output", False),
            extra=extra,
        )
        self.cycle += 1
        return snapshot

    def _finalise(self) -> tuple[str, list[dict]]:
        sim_id = str(uuid.uuid4())
        trace = [s.to_dict() for s in self.snapshots]
        return sim_id, trace
