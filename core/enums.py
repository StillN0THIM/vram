from __future__ import annotations
from enum import Enum

class ModelRole(str,Enum):
    ROUTER =    "router"
    CODER =     "coder" 
    REASONER =  "reasoner"
    TOOL =      "tool"

class StepOutcomeCategory(str,Enum):
    HIT = "hit"
    FULLY_HIDDEN = "fully_hidden"
    PARTIALLY_HIDDEN = "partially_hidden"
    FULLY_COLD = "fully_cold"