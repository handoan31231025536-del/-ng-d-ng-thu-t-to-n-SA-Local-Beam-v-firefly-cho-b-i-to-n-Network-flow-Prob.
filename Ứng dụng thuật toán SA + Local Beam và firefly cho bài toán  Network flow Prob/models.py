"""
models.py  --  THE DATA

Two simple containers used by every other file:

  Network : the map. Nodes and edges. Each edge has only a CAPACITY now
            (the most units it can carry). There is no cost and no demand:
            the goal is to push as much as possible from s to t.
  Result  : what an algorithm returns after it finishes.
"""
from dataclasses import dataclass, field

INF = float("inf")


@dataclass
class Network:
    """A directed graph for the MAXIMUM FLOW problem.

    n      : number of nodes, numbered 0 .. n-1
    s      : source node (where the flow starts)   -> always node 0
    t      : target node (where the flow must end) -> always node n-1
    edges  : list of (u, v, capacity). Edge number i is edges[i].
    """
    n: int
    s: int
    t: int
    edges: list

    def to_dict(self):
        return {"n": self.n, "s": self.s, "t": self.t,
                "edges": [list(e) for e in self.edges]}

    @staticmethod
    def from_dict(d):
        # e[:3] so old files that also stored a cost still load
        return Network(int(d["n"]), int(d["s"]), int(d["t"]),
                       [tuple(int(x) for x in e[:3]) for e in d["edges"]])


@dataclass
class Result:
    """The answer returned by any algorithm."""
    name: str                                      # "Exact (Edmonds-Karp)", ...
    value: float = 0.0                             # total flow from s to t (bigger = better)
    feasible: bool = False                         # True = no edge is over capacity
    edge_flow: list = field(default_factory=list)  # flow on each edge
    time: float = 0.0                              # seconds the run took
    evals: int = 0                                 # how many times fitness was computed
    history: list = field(default_factory=list)    # best "flow minus penalty" after each round
    extra: str = ""                                # free text (parameters used)
