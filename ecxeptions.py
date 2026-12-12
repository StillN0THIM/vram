from __future__ import annotations

class VramSchedulerError(Exception):
    """ base class for exception handling"""

class ConfigurationError(VramSchedulerError):
    """  """

class UnknownModelError(VramSchedulerError):
    def __init__(self, model_id:str):
        self.model_id = model_id
        super().__init__(f"Unknown model id:{model_id}")

class InsufficientVramError(VramSchedulerError):
    def __init__(self, needed_gb: float, free_gb: float):
        self.needed_gb = needed_gb
        self.free_gb = free_gb
        super().__init__(
            f"Cannot free enough VRAM: need {needed_gb:.3f} GB, only "
            f"{free_gb:.3f} GB free/evictable."
        )    

class WorkflowGraphError(VramSchedulerError):
    """"""

class SchedulerConstructionError(VramSchedulerError):
    """"""

class BackendOperationNotSupportedError(VramSchedulerError, NotImplementedError):
    """"""