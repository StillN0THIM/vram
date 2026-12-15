from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Dict, List
from ..core.cost_model import CostModel
from ..core.enums import StepOutcomeCategory
from ..core.gpu_state import GpuState
from ..core.model_spec import ModelSpec
from ..core.workflow import WorkflowInstance, WorkflowNode
from .eviction import LruEviction


@dataclass(frozen=True)
class StepOutcome:
    stall_s: float
    category: StepOutcomeCategory

    @property
    def was_prefetched(self) -> bool:
        return self.category != StepOutcomeCategory.FULLY_COLD


class Scheduler(ABC):
    name: ClassVar[str]

    def __init__(self, gpu: GpuState, specs: Dict[str, ModelSpec]):
        self.gpu = gpu
        self.specs = specs
        self._cold_miss_eviction = LruEviction(gpu)

    def ensure_ready(self, model_id: str, sim_time: float) -> StepOutcome:
        state = self.gpu.get_state(model_id)

        if state.resident:
            self.gpu.touch(model_id, sim_time)
            return StepOutcome(0.0, StepOutcomeCategory.HIT)

        if state.loading:
            if self.gpu.settle(model_id, sim_time):
                self.gpu.touch(model_id, sim_time)
                return StepOutcome(0.0, StepOutcomeCategory.FULLY_HIDDEN)
            finish_at = state.load_finish_at
            stall = finish_at - sim_time
            self.gpu.mark_resident_now(model_id, finish_at)
            return StepOutcome(stall, StepOutcomeCategory.PARTIALLY_HIDDEN)

        return self._handle_fully_cold(model_id, sim_time)

    def _handle_fully_cold(self, model_id: str, sim_time: float) -> StepOutcome:
        spec = self.specs[model_id]
        self.gpu.make_room(
            spec.vram_gb,
            protect={model_id},
            pick_victim=self._cold_miss_eviction.choose_victim,
        )
        stall = CostModel.stall_for_cold_reload(spec)
        finish_at = sim_time + stall
        self.gpu.mark_resident_now(model_id, finish_at)
        return StepOutcome(stall, StepOutcomeCategory.FULLY_COLD)

    def on_workflow_arrival(self, workflow: WorkflowInstance, sim_time: float) -> None:
        """"""
    @abstractmethod
    def on_step_start(
        self,
        workflow: WorkflowInstance,
        order: List[WorkflowNode],
        idx: int,
        sim_time: float,
        exec_time_s: float,
    ) -> None:
        """"""