from __future__ import annotations
import itertools
import random
from abc import ABC,abstractmethod
from typing import Dict, List,Sequence,Tuple
from ..exceptions import UnknownModelError
from .model_spec import ModelSpec
from .workflow import WorkflowGraph,WorkflowInstance,WorkflowNode

class TokenSampler:
    def __init__(self,rng:random.Random):
        self._rng = rng
    
    def router_tokens(self) -> Tuple[int,int]:
        return self._rng.randint(80,220),self._rng.randint(15,40)
    
    def coder_tokens(self) -> Tuple[int,int]:
        return self._rng.randint(200,900),self._rng.randint(150,700)
    
    def reasoner_tokens(self) -> Tuple[int,int]:
        return self._rng.randint(150,700),self._rng.randint(200,900)
    
    def tool_tokens(self) -> Tuple[int,int]:
        return self._rng.randint(50,150), self._rng.randint(10,60)

class WorkflowTemplate(ABC):
    name:str
    weight: float
    @abstractmethod
    def build(self,tokens:TokenSampler) -> WorkflowGraph:
        """"""

class SimpleCodeTemplate(WorkflowTemplate):
    name = "simple_code"
    weight = 0.3
    
    def build (self,tokens:TokenSampler) -> WorkflowGraph:
        ri , ro = tokens.router_tokens()
        ci , co =  tokens.coder_tokens()
        return WorkflowGraph([
            WorkflowNode("route","router",ri,ro),
            WorkflowNode("code","coder",ci,co,deps=("route",)),
        ])

class ReasonThenCodeTemplate(WorkflowTemplate):
    name = "reason_then_code"
    weight = 0.25

    def build(self, tokens: TokenSampler) -> WorkflowGraph:
        ri, ro = tokens.router_tokens()
        qi, qo = tokens.reasoner_tokens()
        ci, co = tokens.coder_tokens()
        return WorkflowGraph([
            WorkflowNode("route", "router", ri, ro),
            WorkflowNode("reason", "reasoner", qi, qo, deps=("route",)),
            WorkflowNode("code", "coder", ci, co, deps=("reason",)),
        ])

class IterativeRefineTemplate(WorkflowTemplate):
    name = "iterative_refine"
    weight = 0.15

    def build(self, tokens: TokenSampler) -> WorkflowGraph:
        ri, ro = tokens.router_tokens()
        c1i, c1o = tokens.coder_tokens()
        qi, qo = tokens.reasoner_tokens()
        c2i, c2o = tokens.coder_tokens()
        return WorkflowGraph([
            WorkflowNode("route", "router", ri, ro),
            WorkflowNode("draft", "coder", c1i, c1o, deps=("route",)),
            WorkflowNode("critique", "reasoner", qi, qo, deps=("draft",)),
            WorkflowNode("revise", "coder", c2i, c2o, deps=("critique",)),
        ])

class BranchJoinTemplate(WorkflowTemplate):
    name = "branch_join"
    weight = 0.15

    def build(self, tokens: TokenSampler) -> WorkflowGraph:
        ri, ro = tokens.router_tokens()
        qi, qo = tokens.reasoner_tokens()
        ti, to = tokens.tool_tokens()
        ai, ao = tokens.coder_tokens()
        return WorkflowGraph([
            WorkflowNode("route", "router", ri, ro),
            WorkflowNode("reason_branch", "reasoner", qi, qo, deps=("route",)),
            WorkflowNode("tool_branch", "tool", ti, to, deps=("route",)),
            WorkflowNode(
                "aggregate", "coder", ai, ao, deps=("reason_branch", "tool_branch")
            ),
        ])

class WorkflowFactory:

    DEFAULT_TEMPLATES: Sequence[WorkflowTemplate] = (
        SimpleCodeTemplate(),
        SimpleReasonTemplate(),
        ReasonThenCodeTemplate(),
        IterativeRefineTemplate(),
        BranchJoinTemplate(),
    )

    def __init__(
        self,
        specs: Dict[str, ModelSpec],
        seed: int = 0,
        templates: Sequence[WorkflowTemplate] = DEFAULT_TEMPLATES,
    ):
        self.specs = specs
        self._rng = random.Random(seed)
        self._tokens = TokenSampler(self._rng)
        self._counter = itertools.count(1)
        self._templates: List[WorkflowTemplate] = list(templates)
        self._weights: List[float] = [t.weight for t in self._templates]

    def generate_stream(
        self, n: int, interarrival_s: float = 2.0
    ) -> List[WorkflowInstance]:
        instances: List[WorkflowInstance] = []
        arrival_time = 0.0
        for _ in range(n):
            template = self._rng.choices(self._templates, weights=self._weights, k=1)[0]
            graph = template.build(self._tokens)
            for node in graph.topo_order():
                if node.model_id not in self.specs:
                    raise UnknownModelError(node.model_id)
            instances.append(
                WorkflowInstance(
                    workflow_id=f"wf-{next(self._counter):04d}",
                    template_name=template.name,
                    arrival_time=arrival_time,
                    graph=graph,
                )
            )
            arrival_time += interarrival_s
        return instances