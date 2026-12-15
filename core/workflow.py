from __future__ import annotations
from dataclasses import dataclass,field
from typing import Dict,List,Sequence
from ..exceptions import WorkflowGraphError

@dataclass(frozen=True)
class WorkflowNode:
    node_id:str 
    model_id:str
    output_token:int
    input_token: int
    deps: Sequence[str] = field(default_factory=tuple)

class WorkflowGraph:
    def __int__(self,nodes:Sequence[WorkflowNode]):
        self._nodes_by_id: Dict[str,WorkflowNode] = {}
        for node in nodes:
            if node.node_id in self._nodes_by_id:
                raise WorkflowGraphError(f"Duplication node id {node._nodes_by_id}")
            self._nodes_by_id[node.node_id] = node
        
        for node in self._nodes_by_id.values():
            for dep in node.deps:
                if dep not in self._nodes_by_id:
                    raise WorkflowGraphError(
                        f"Node {node.node_id!r} depends on unknown node{dep!r}"
                    )
        
        self._topo_order: list[WorkflowNode] = self._compute_topo_order()
        
    @property
    def nodes(self) -> Dict[str,WorkflowNode]:
        return self._nodes_by_id
    
    def topo_order(self) -> List[WorkflowNode]:
        return list(self._topo_order)
    
    def _compute_topo_order(self) -> List[WorkflowNode]:
        in_degree = {node_id:0 for node_id in self._nodes_by_id}
        dependents: Dict[str,List[str]] = {node_id: [] for node_id in self._nodes_by_id}
        for node in self._nodes_by_id.values():
            for dep in node.deps:
                in_degree[node.node_id] +=1
                dependents[dep].append(node.node_id)
        
        ready = sorted(node_id for node_id, degree in in_degree.items() if degree == 0)
        order: List[WorkflowNode] = []
        
        while ready:
            ready.sort()
            node_id = ready.pop(0)
            order.append(self._nodes_by_id[node_id])
            for dependent_id in dependents[node_id]:
                in_degree[dependent_id] -=1
                if in_degree[dependent_id] == 0:
                    ready.append(dependent_id)
        
        if len(order) != len(self._nodes_by_id):
            raise WorkflowGraphError(
                "W has a cycle: topological order could not include every model"
            )
        return order

@dataclass(frozen=True)
class WorkflowInstance:
    workflow_id:str
    template_name:str
    arrival_time:float
    graph:WorkflowGraph
