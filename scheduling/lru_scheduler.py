from __future__ import annotations
from typing import List
from ..core.workflow import WorkflowNode, WorkflowInstance
from .base_scheduler import Scheduler

class LruSchudler(Scheduler):
    name = "lru"
    
    def on_step_start(
        self,
        workflow: WorkflowInstance,
        order: List[WorkflowNode],
        idx: int,
        sim_time: float,
        exec_time_s: float,
    ) -> None:
        """"""