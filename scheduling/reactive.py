from __future__ import annotations
from typing import Dict, List, Optional
from ..core.gpu_state import GpuState
from ..core.model_spec import ModelSpec
from ..core.workflow import WorkflowInstance, WorkflowNode
from .base_scheduler import Scheduler
from .eviction import LruEviction

class ReactiveScheduler(Scheduler):
    name = "reactive"
    LATE_START_FRACTION = 0.8

    def __init__(self, gpu: GpuState, specs: Dict[str, ModelSpec]):
        super().__init__(gpu, specs)
        self._eviction = LruEviction(gpu)

    def on_step_start(
        self,
        workflow: WorkflowInstance,
        order: List[WorkflowNode],
        idx: int,
        sim_time: float,
        exec_time_s: float,
    ) -> None:
        if any(state.loading for state in self.gpu.states.values()):
            return
        target = self._next_step_target(order, idx)
        if target is None:
            return
        needed_gb = self.specs[target].vram_gb
        current_model_id = order[idx].model_id

        if not self.gpu.has_room_for(needed_gb):
            candidates = self.gpu.resident_evictable_ids(
                protect={current_model_id, target}
            )
            if not candidates:
                return
            self.gpu.evict(self._eviction.choose_victim(candidates))

        late_start_offset = self.LATE_START_FRACTION * exec_time_s
        self.gpu.start_load(target, sim_time + late_start_offset)

    def _next_step_target(self, order: List[WorkflowNode], idx: int) -> Optional[str]:

        if idx + 1 >= len(order):
            return None
        candidate = order[idx + 1].model_id
        state = self.gpu.get_state(candidate)
        if state.resident or state.loading:
            return None  
        return candidate