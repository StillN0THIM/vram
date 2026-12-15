from __future__ import annotations
from typing import Dict, List, Optional
from ..core.gpu_state import GpuState
from ..core.model_spec import ModelSpec
from ..core.workflow import WorkflowInstance, WorkflowNode
from .base_scheduler import Scheduler
from .eviction import BeladyEviction


class GraphAwareScheduler(Scheduler):
    name = "graph_aware"

    def __init__(self, gpu: GpuState, specs: Dict[str, ModelSpec]):
        super().__init__(gpu, specs)
        self._eviction = BeladyEviction()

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
        target_idx = self._find_next_swap(order, idx)
        if target_idx is None:
            return

        target_model_id = order[target_idx].model_id
        needed_gb = self.specs[target_model_id].vram_gb
        current_model_id = order[idx].model_id

        if not self.gpu.has_room_for(needed_gb):
            candidates = self.gpu.resident_evictable_ids(
                protect={current_model_id, target_model_id}
            )
            if not candidates:
                return 
            self._eviction.set_context(order, idx)
            victim = self._eviction.choose_victim(candidates)
            if self._eviction.next_use_index(victim) <= target_idx:
                return

            self.gpu.evict(victim)

        self.gpu.start_load(target_model_id, sim_time)

    def _find_next_swap(self, order: List[WorkflowNode], idx: int) -> Optional[int]:
        for j in range(idx + 1, len(order)):
            state = self.gpu.get_state(order[j].model_id)
            if not state.resident and not state.loading:
                return j
        return None