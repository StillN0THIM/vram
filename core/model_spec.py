from __future__ import annotations
from dataclasses import dataclass
from ..exceptions import ConfigurationError
from .enums import ModelRole

@dataclass(frozen=True)
class ModelSpec:
    model_id:str
    role:ModelRole
    vram_gb:float
    reload_latency_s:float
    tokens_per_s:float
    prefill_s_per_1k_tokens:float
    pinned:bool = False

    def __post_init__(self)->None:
        if not self.model_id:
            raise ConfigurationError("ModelSpec.model_id must be non-empty")
        if not self.vram_gb:
            raise ConfigurationError(
                f"ModelSpec {self.model_id!r}:vram_gb must be > 0,get {self.vram_gb}"
            )
        if self.reload_latency_s < 0:
            raise ConfigurationError(
                f"ModelSpec {self.model_id!r}: reload_latency_s must be >= 0, "
                f"got {self.reload_latency_s}."
            )
        if self.tokens_per_s <= 0:
            raise ConfigurationError(
                f"ModelSpec {self.model_id!r}: tokens_per_s must be > 0, "
                f"got {self.tokens_per_s}."
            )
        if self.prefill_s_per_1k_tokens < 0:
            raise ConfigurationError(
                f"ModelSpec {self.model_id!r}: prefill_s_per_1k_tokens must be "
                f">= 0, got {self.prefill_s_per_1k_tokens}."
            )
    @property
    def effective_reload_latency_s(self)->float:
        return 0.0 if self.pinned else self.reload_latency_s