from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class PEState:
    pe_id: list[int]
    accumulator: float
    reg_a: Optional[float]
    reg_b: Optional[float]
    input_ready_a: bool
    input_ready_b: bool
    active: bool
    stall: bool
    instruction: str
    cycle: int
    fire_count: int

    def to_dict(self) -> dict:
        return {
            "pe_id": self.pe_id,
            "accumulator": self.accumulator,
            "reg_a": self.reg_a,
            "reg_b": self.reg_b,
            "input_ready_a": self.input_ready_a,
            "input_ready_b": self.input_ready_b,
            "active": self.active,
            "stall": self.stall,
            "instruction": self.instruction,
            "cycle": self.cycle,
            "fire_count": self.fire_count,
        }


class ProcessingElement:
    """
    Intel NPU Processing Element — dataflow model.

    Fires (executes MAC) only when both input operands are available.
    Output-stationary: accumulator stays in PE until writeback.
    """

    def __init__(self, row: int, col: int):
        self.row = row
        self.col = col
        self.accumulator: float = 0.0
        self.reg_a: Optional[float] = None
        self.reg_b: Optional[float] = None
        self.input_ready_a: bool = False
        self.input_ready_b: bool = False
        self.active: bool = False
        self.stall: bool = False
        self.instruction: str = "IDLE"
        self.cycle: int = 0
        self.fire_count: int = 0

    def tick(
        self,
        input_a: Optional[float],
        input_b: Optional[float],
        instruction: str = "MAC",
    ) -> None:
        self.reg_a = input_a
        self.reg_b = input_b
        self.input_ready_a = input_a is not None
        self.input_ready_b = input_b is not None
        self.instruction = instruction
        self.cycle += 1

        if instruction == "MAC":
            if self.input_ready_a and self.input_ready_b:
                self.accumulator += float(self.reg_a) * float(self.reg_b)
                self.active = True
                self.stall = False
                self.fire_count += 1
            else:
                self.active = False
                self.stall = True
        elif instruction == "STORE":
            self.active = True
            self.stall = False
        elif instruction == "RESET":
            self.accumulator = 0.0
            self.active = False
            self.stall = False
            self.fire_count = 0
        else:
            self.active = False
            self.stall = False

    def reset_accumulator(self) -> None:
        self.accumulator = 0.0
        self.fire_count = 0

    def state(self) -> PEState:
        return PEState(
            pe_id=[self.row, self.col],
            accumulator=round(self.accumulator, 6),
            reg_a=round(self.reg_a, 6) if self.reg_a is not None else None,
            reg_b=round(self.reg_b, 6) if self.reg_b is not None else None,
            input_ready_a=self.input_ready_a,
            input_ready_b=self.input_ready_b,
            active=self.active,
            stall=self.stall,
            instruction=self.instruction,
            cycle=self.cycle,
            fire_count=self.fire_count,
        )
