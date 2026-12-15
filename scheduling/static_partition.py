from __future__ import annotations
from typing import Dict, List, Optional, Sequence
from ..core.gpu_state import GpuState
from ..core.model_spec import ModelSpec
from ..core.workflow import WorkflowInstance, WorkflowNode
from .base_scheduler import Scheduler


class StaticPartitionScheduler(Scheduler):
    name = "static_partition"

    def __init__(
        self,
        gpu: GpuState,
        specs: Dict[str, ModelSpec],
        resident_model_ids: Optional[Sequence[str]] = None,
    ):
        super().__init__(gpu, specs)
        chosen = (
            list(resident_model_ids)
            if resident_model_ids is not None
            else self._auto_select_partition()
        )
        for model_id in chosen:
            state = self.gpu.get_state(model_id)
            if not state.spec.pinned:
                state.resident = True

    def _auto_select_partition(self) -> List[str]:
        chosen: List[str] = []
        used_gb = self.gpu.used_gb()
        for model_id, spec in self.specs.items():
            if spec.pinned:
                continue
            if used_gb + spec.vram_gb > self.gpu.capacity_gb + GpuState.EPSILON_GB:
                continue
            chosen.append(model_id)
            used_gb += spec.vram_gb
        return chosen

    def on_step_start(
        self,
        workflow: WorkflowInstance,
        order: List[WorkflowNode],
        idx: int,
        sim_time: float,
        exec_time_s: float,
    ) -> None:
        """"""