from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class BufferSnapshot:
    name: str
    shape: list[int]
    data: list
    occupied_bytes: int
    total_bytes: int
    utilization: float
    last_access_cycle: int

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "shape": self.shape,
            "data": self.data,
            "occupied_bytes": self.occupied_bytes,
            "total_bytes": self.total_bytes,
            "utilization": round(self.utilization, 4),
            "last_access_cycle": self.last_access_cycle,
        }


class GlobalBuffer:
    """
    On-chip SRAM buffer shared between DMA engine and PE array.
    Models the Intel NPU tile buffer (~2-4 MB).
    """

    def __init__(self, capacity_kb: int = 256):
        self.capacity_bytes = capacity_kb * 1024
        self.tiles: dict[str, np.ndarray] = {}
        self.last_access: dict[str, int] = {}

    def load_tile(self, name: str, data: np.ndarray, cycle: int) -> None:
        self.tiles[name] = data.astype(np.float32).copy()
        self.last_access[name] = cycle

    def read_tile(self, name: str, cycle: int) -> Optional[np.ndarray]:
        if name in self.tiles:
            self.last_access[name] = cycle
            return self.tiles[name]
        return None

    def write_tile(self, name: str, data: np.ndarray, cycle: int) -> None:
        self.tiles[name] = data.astype(np.float32).copy()
        self.last_access[name] = cycle

    def occupied_bytes(self) -> int:
        return sum(arr.nbytes for arr in self.tiles.values())

    def snapshot(self, name: str, cycle: int) -> Optional[BufferSnapshot]:
        if name not in self.tiles:
            return None
        data = self.tiles[name]
        occ = self.occupied_bytes()
        # Flatten multi-dimensional arrays to 2D for display
        if data.ndim > 2:
            data_2d = data.reshape(data.shape[0], -1)
        else:
            data_2d = data
        return BufferSnapshot(
            name=name,
            shape=list(data.shape),
            data=[[round(float(v), 4) for v in row] for row in data_2d],
            occupied_bytes=occ,
            total_bytes=self.capacity_bytes,
            utilization=occ / self.capacity_bytes,
            last_access_cycle=self.last_access.get(name, -1),
        )

    def snapshot_all(self, cycle: int) -> dict[str, dict]:
        result = {}
        for name in self.tiles:
            snap = self.snapshot(name, cycle)
            if snap:
                result[name] = snap.to_dict()
        return result


@dataclass
class DMATransfer:
    name: str
    data: np.ndarray
    start_cycle: int
    end_cycle: int
    complete: bool = False


class DMAEngine:
    """
    DMA engine modelling DRAM→SRAM data transfers for Intel NPU.
    Bandwidth: ~25.6 bytes/cycle (approximating ~150 GB/s at 6 GHz).
    """

    def __init__(self, bandwidth_bytes_per_cycle: int = 32):
        self.bandwidth = bandwidth_bytes_per_cycle
        self.pending: list[DMATransfer] = []
        self.completed: list[DMATransfer] = []
        self.active: bool = False

    def schedule_transfer(
        self, name: str, data: np.ndarray, start_cycle: int
    ) -> int:
        latency = max(1, data.nbytes // self.bandwidth)
        end_cycle = start_cycle + latency
        self.pending.append(
            DMATransfer(
                name=name, data=data, start_cycle=start_cycle, end_cycle=end_cycle
            )
        )
        return end_cycle

    def tick(self, cycle: int, buffer: GlobalBuffer) -> list[str]:
        completed_names: list[str] = []
        still_pending: list[DMATransfer] = []
        for t in self.pending:
            if cycle >= t.end_cycle and not t.complete:
                buffer.load_tile(t.name, t.data, cycle)
                t.complete = True
                self.completed.append(t)
                completed_names.append(t.name)
            else:
                still_pending.append(t)
        self.pending = still_pending
        self.active = len(self.pending) > 0
        return completed_names

    def dma_progress(self, cycle: int) -> float:
        if not self.pending:
            return 1.0
        t = self.pending[0]
        total = max(1, t.end_cycle - t.start_cycle)
        elapsed = cycle - t.start_cycle
        return min(1.0, max(0.0, elapsed / total))
