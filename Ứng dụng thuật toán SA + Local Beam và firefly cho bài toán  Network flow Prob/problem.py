"""
problem.py  --  HOW A PLAN IS REPRESENTED AND SCORED

This is the heart shared by BOTH metaheuristics. It answers:

  * What is a plan?          -> `alloc`, a list of whole numbers, one per
                                candidate path: how many units go on that path.
                                (The total is NOT fixed: sending more is the goal.)
  * How good is a plan?      -> the FITNESS FUNCTION (lower = better):
                                fitness = PENALTY * overload - total_flow
  * How do we tweak a plan?  -> `neighbor` (move units, add units, or remove units)
  * How do we start?         -> `random_alloc`
  * How does Firefly use it? -> `decode` (turn decimals in [0,1] into an alloc)
"""
import time

import numpy as np

from models import Result
from paths import build_path_set


class FlowProblem:
    def __init__(self, net, K=40):
        self.net = net

        # --- candidate paths and table A ---
        found = build_path_set(net, K)
        if not found:
            raise ValueError("There is no path from s to t in this graph.")
        self.P = len(found)                       # number of candidate paths
        E = len(net.edges)
        # A[e, p] = 1 if path p uses edge e, else 0
        self.A = np.zeros((E, self.P), dtype=np.int64)
        for p, (_, edges) in enumerate(found):
            for e in edges:
                self.A[e, p] = 1

        self.capacity = np.array([e[2] for e in net.edges], dtype=np.int64)
        self.path_edges = [np.array(edges, dtype=np.int64) for _, edges in found]

        # bottleneck of a path = smallest capacity along it = the most units
        # that path could carry if it were alone on the map.
        self.bottleneck = np.array([min(self.capacity[e] for e in edges)
                                    for _, edges in found], dtype=np.int64)

        # Upper bound on the answer: nothing can leave s faster than the
        # total capacity of the edges leaving s.
        self.upper = int(sum(c for (u, v, c) in net.edges if u == net.s))

        # Penalty per overloaded unit. Must be > 1 so that removing a unit that
        # overloads an edge (-1 flow, -1 overload) always improves the score.
        self.penalty = 2

        self.evals = 0                            # counts fitness calls

    # ------------------------------------------------------------------
    # THE FITNESS FUNCTION
    # ------------------------------------------------------------------
    def evaluate(self, alloc):
        """Return (fitness, total_flow, total_overload) for a plan."""
        self.evals += 1
        flow = self.A @ alloc                                  # units on each EDGE
        overload = int(np.maximum(flow - self.capacity, 0).sum())
        total_flow = int(alloc.sum())          # every path ends at t, so this is the flow into t
        return self.penalty * overload - total_flow, total_flow, overload

    def fitness(self, alloc):
        """Just the fitness number (lower is better)."""
        return self.evaluate(alloc)[0]

    # ------------------------------------------------------------------
    # CREATING AND CHANGING PLANS
    # ------------------------------------------------------------------
    def random_alloc(self, rng):
        """A random starting plan: a random total split over random paths
        (shorter paths get a bit more weight)."""
        total = int(rng.integers(0, self.upper + 1))
        weights = 1.0 / (np.arange(self.P) + 1.0)
        weights *= rng.random(self.P) + 0.2
        return rng.multinomial(total, weights / weights.sum()).astype(np.int64)

    def random_move(self, alloc, rng, max_step):
        """Pick ONE small change of 1..max_step units, WITHOUT applying it.
        A move is a tuple (from_path, to_path, units):
             (i, j, d)   : move d units from path i to path j
             (-1, j, d)  : add d units to path j        (from_path = -1)
             (i, -1, d)  : remove d units from path i   (to_path   = -1)
        """
        used = np.flatnonzero(alloc)                   # paths that carry something
        kind = int(rng.integers(3))                    # 0 = move, 1 = add, 2 = remove
        if len(used) == 0 or (kind == 0 and self.P < 2):
            kind = 1                                   # nothing to move or remove
        if kind == 0:
            giver = int(rng.choice(used))
            taker = int(rng.integers(self.P - 1))
            if taker >= giver:
                taker += 1
            return (giver, taker, int(rng.integers(1, min(int(alloc[giver]), max_step) + 1)))
        if kind == 1:
            return (-1, int(rng.integers(self.P)), int(rng.integers(1, max_step + 1)))
        p = int(rng.choice(used))
        return (p, -1, int(rng.integers(1, min(int(alloc[p]), max_step) + 1)))

    def apply_move(self, alloc, move):
        """Return a NEW plan = alloc with the move applied."""
        src, dst, units = move
        new = alloc.copy()
        if src >= 0:
            new[src] -= units
        if dst >= 0:
            new[dst] += units
        return new

    def neighbor(self, alloc, rng, max_step):
        """A NEIGHBOR = the plan after one random move."""
        return self.apply_move(alloc, self.random_move(alloc, rng, max_step))

    def decode(self, position):
        """Used by Firefly. Turn a position (one decimal in [0,1] per path)
        into a VALID whole-number plan, using "greedy repair":

          1. Rank the paths by their position value, biggest first.
          2. Go down the ranking. For each path, the wish is
                 wish = round(position * bottleneck)
             but we only send what still fits: min(wish, spare capacity left
             on every edge of that path).
          3. Subtract what was sent from the spare capacities.

        So a larger position value means "this path gets served earlier and
        asks for more". The result never overloads any edge.
        """
        x = np.clip(np.asarray(position, dtype=float), 0.0, 1.0)
        wish = np.rint(x * self.bottleneck).astype(np.int64)
        spare = self.capacity.copy()
        alloc = np.zeros(self.P, dtype=np.int64)
        for p in np.argsort(-x):
            if wish[p] <= 0:
                continue
            edges = self.path_edges[p]
            send = min(int(wish[p]), int(spare[edges].min()))
            if send > 0:
                alloc[p] = send
                spare[edges] -= send
        return alloc

    # ------------------------------------------------------------------
    # PACKAGING THE FINAL ANSWER
    # ------------------------------------------------------------------
    def to_result(self, name, alloc, start_time, history, extra=""):
        _, total_flow, overload = self.evaluate(alloc)
        return Result(name, value=total_flow, feasible=(overload == 0),
                      edge_flow=(self.A @ alloc).tolist(),
                      time=time.perf_counter() - start_time,
                      evals=self.evals, history=history, extra=extra)
