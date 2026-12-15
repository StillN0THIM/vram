from __future__ import annotations
from abc import ABC,abstractmethod
from typing import Sequence
from ..core.gpu_state import GpuState
from ..core.workflow import WorkflowNode

class EvictionPolicy(ABC):
    
    @abstractmethod
    def choose_victim(self, candidates: Sequence[str]) -> str:
        """"""

class LruEviction(EvictionPolicy):
    def __init__(self, gpu: GpuState):
        self._gpu = gpu

    def choose_victim(self, candidates: Sequence[str]) -> str:
        return min(
            candidates,
            key=lambda model_id: self._gpu.get_state(model_id).last_used_at,
        )

class BeyondyEviction(EvictionPolicy):
    def __init__(self) -> None:
        self._order: Sequence[WorkflowNode] = ()
        self._from_idx: int = 0

    def set_context(self, order: Sequence[WorkflowNode], from_idx: int) -> None:
        self._order = order
        self._from_idx = from_idx
    
    def next_use_index(self,model_id: str)-> float:
        for j in range(self._from_idx+1 , len(self._order)):
            if self._order[j].model_id == model_id:
                return j 
        return float("inf")
    
    def choose_victim(self, candidates: Sequence[str]) -> str:
        return max(candidates,key=self.next_use_index)