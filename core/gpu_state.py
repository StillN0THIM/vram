from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

from ..exceptions import ConfigurationError, InsufficientVramError, UnknownModelError
from .model_spec import ModelSpec

@dataclass 
class ModelState:
    spec: ModelSpec
    resident: bool = False
    loading: bool=False
    load_finish_at: Optional[float] = None
    load_used_at: float = float("-inf")
    
    @property
    def vram_gb(self) -> float:
        return self.spec.vram_gb
    
    def occupies_vram(self)->bool:
        return self.resident or self.loading

class GpuState:
    EPSILON_GB = 1e-9
    
    def __init__(self,capacity_gb:float, specs:Dict[str,ModelSpec]):
        if capacity_gb <= 0:
            raise ConfigurationError(f"GPU capacity_gb must be >0,got{capacity_gb}")
        pinned_gb = sum(s.vram_gb for s in specs.values() if s.pinned)
        if pinned_gb > capacity_gb + self.EPSILON_GB:
            raise ConfigurationError(
                f"pinned models alone need{pinned_gb:.3f}GB, which exceeds"
                f"the {capacity_gb:.3f}GB GPU capacity."
            )
        self.capacity_gb =capacity_gb
        self.specs = dict(specs)
        self.states:Dict[str,ModelState] = {
            model_id: ModelState(spec=spec) for model_id, spec in specs.items()
        }
        for State in self.states.values():
            if self.states.spec.pinned:
                State.resident = True
    
    def get_state(self,model_id:str) -> ModelState:
        try:
            return self.states[model_id]
        except KeyError:
            raise UnknownModelError(model_id) from None
    
    def used_gb(self) -> float:
        return sum(s.vram for s in self.states.values() if s.occupies_vram())
    
    def free_gb(self) -> float:
        return self.capacity_gb - self.used_gb()
    
    def has_room_for(self,needed_gb:float) -> bool:
        return self.free_gb()>= needed_gb - self.EPSILON_GB
    
    def resident_evictable_ids(self,protect:Iterable[str]=()) -> List[str]:
        protect_set = set(protect)
        return[
            model_id for model_id,state in self.states.items()
            if state.resident and not state.spec.pinned and model_id not in protect_set
        ]
    
    def make_room(
        self,
        needed_gb: float,
        protect:Iterable[str],
        pick_victim: Callable[[List[str]],str]
    )->None:
        while not self.has_room_for(needed_gb):
            candidates = self.resident_evictable_ids(protect)
            if not candidates:
                raise InsufficientVramError(needed_gb,self.free_gb())
            self.evict(pick_victim(candidates))
    
    def evict(self,model_id:str) -> None:
        state = self.get_state(model_id)
        if state.spec.pinned:
            raise ConfigurationError(f"refusing to evict pinned model{model_id!r}")
        state.resident = False
        state.loading = False
        state.load_finish_at = None
    
    def start_load(self,model_id:str,sim_time:float) -> None:
        state = self.get_state(model_id)
        if state.resident or state.loading:
            return
        state.loading = True
        state.load_finish_at = sim_time+ state.spec.reload_latency_s
    
    def settle(self,model_id:str,sim_time:float) -> bool:
        state = self.get_state(model_id)
        if state.loading and sim_time >= state.load_finish_at:
            state.loading = False
            state.resident = True
            state.load_finish_at = None
            return True
        return False

    def mark_resident_now(self,model_id:str,sim_time:float)->None:
        state = self.get_state(model_id)
        state.resident = True
        state.loading = False
        state.load_finish_at = None
        self.touch(model_id,sim_time)
    
    def touch(self,model_id:str,sim_time:float)->None:
        self.get_state(model_id).last_used_at=sim_time