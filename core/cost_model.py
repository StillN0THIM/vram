from __future__ import annotations
from .model_spec import ModelSpec

class CostModel:
    
    @staticmethod
    def exec_time_s(spec:ModelSpec,input_tokens: int, output_token: int) -> float:
        prefill_s = (input_tokens /1000.0) * spec.prefill_s_per_1k_token
        decode_s = output_token / spec.tokens_per_s
        return prefill_s+decode_s
    
    @staticmethod
    def hidden_reload_remainder(reload_latency_s:float,lead_time_s:float) -> float:
        return max(0.0,reload_latency_s - lead_time_s)
    
    @classmethod
    def stall_for_cold_reload(cls,spec:ModelSpec) -> float:
        return cls.hidden_reload_remainder(spec.effective_reload_latency_s,lead_time_s=0.0)