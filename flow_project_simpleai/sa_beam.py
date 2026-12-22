"""
sa_beam.py  --  SIMULATED ANNEALING + LOCAL BEAM SEARCH, built on `simpleai`

The library `simpleai` (simpleai.search.local) already contains
    beam(...)                 -> Local Beam Search      (no worse moves ever)
    simulated_annealing(...)  -> SA, but with ONE state (no beam)
but NOT the combination we need. Both are thin wrappers around the library's
generic driver `_local_search(problem, expander, ...)`, so we plug our OWN
expander into that same driver. That is the combination.

What the LIBRARY gives us                 What WE write
------------------------------------      ---------------------------------------
SearchProblem  (base class)               MaxFlowSearch   (our problem)
SearchNodeValueOrdered (node + value)     sa_beam_expander (SA filter + shared pool)
BoundedPriorityQueue   (the beam)         temperature schedule + T0 estimate
node.expand(local_search=True)
_local_search          (the main loop)

simpleai MAXIMIZES `value`. Our fitness is minimized, so value = -fitness,
i.e.  value = total_flow - 2 * overload.
"""
import math
import random
import time

import numpy as np
from simpleai.search import SearchProblem
from simpleai.search.local import _local_search

from problem import FlowProblem


class MaxFlowSearch(SearchProblem):
    """Our max-flow problem written in the interface simpleai expects.

    A STATE is a tuple of ints: how many units go on each candidate path
    (the plan `alloc`; a tuple because simpleai wants hashable states).
    """

    def __init__(self, flow_problem, rng, nbrs):
        super().__init__(initial_state=None)
        self.fp = flow_problem
        self.rng = rng                                  # numpy random generator
        self.nbrs = nbrs                                # neighbors per state
        self.max_step = max(1, flow_problem.upper // 3)  # biggest move (shrinks as T falls)

    # --- the four methods the library's local search calls ----------------
    def generate_random_state(self):
        """A random starting plan (used to fill the beam)."""
        return tuple(self.fp.random_alloc(self.rng).tolist())

    def actions(self, state):
        """The moves we may take from `state`.
        The full list of moves is huge, so we return a RANDOM SAMPLE of
        `nbrs` moves: that is exactly 'generate `nbrs` neighbors'."""
        alloc = np.array(state, dtype=np.int64)
        return [self.fp.random_move(alloc, self.rng, self.max_step)
                for _ in range(self.nbrs)]

    def result(self, state, action):
        """The new state after taking a move."""
        alloc = np.array(state, dtype=np.int64)
        return tuple(self.fp.apply_move(alloc, action).tolist())

    def value(self, state):
        """How good a state is (simpleai: bigger = better)."""
        return -self.fp.fitness(np.array(state, dtype=np.int64))


def sa_local_beam(net, beam=8, nbrs=6, iters=300, cooling=0.985, K=40,
                  seed=None, T0=None):
    """
    beam    : how many states we keep each round (beam width)
    nbrs    : neighbors generated per state, per round
    iters   : number of rounds
    cooling : T is multiplied by this after every round (0.985 = cool slowly)
    K       : number of candidate paths
    T0      : starting temperature (None = estimate it automatically)
    """
    start = time.perf_counter()
    problem = FlowProblem(net, K)
    search = MaxFlowSearch(problem, np.random.default_rng(seed), nbrs)
    metropolis_rng = random.Random(seed)       # random numbers for the SA test

    # Shared notebook between the main call and the expander.
    info = {"T0": T0, "best": None, "history": []}

    def schedule(iteration):
        """Temperature at a given round (geometric cooling), as in simpleai's
        `schedule` argument of simulated_annealing."""
        return info["T0"] * cooling ** iteration

    def track_best(nodes):
        """The beam may move uphill while hot, so remember the best EVER seen."""
        top = max(nodes, key=lambda n: n.value)
        if info["best"] is None or top.value > info["best"].value:
            info["best"] = top

    def sa_beam_expander(fringe, iteration, viewer):
        """One round of the combined algorithm. `fringe` is the beam
        (simpleai's BoundedPriorityQueue of nodes)."""
        parents = list(fringe)

        # first round only: starting temperature + record the starting best
        if iteration == 0:
            track_best(parents)
            info["history"].append(info["best"].value)
            if info["T0"] is None:                  # T0 ~ typical size of a score change
                changes = [abs(nb.value - p.value)
                           for p in parents for nb in p.expand(local_search=True)]
                info["T0"] = max(float(np.mean(changes)), 1.0)
        T = schedule(iteration)

        # step size shrinks with T: big jumps when hot, tiny tweaks when cold
        search.max_step = max(1, int(round(problem.upper * 0.3 * T / info["T0"])))

        # (a) every beam state makes neighbors; the SA filter decides entry.
        #     delta > 0 means better (simpleai values are maximized).
        pool = []
        for parent in parents:
            for nb in parent.expand(local_search=True):
                delta = nb.value - parent.value          # vs its OWN parent
                if delta >= 0 or metropolis_rng.random() < math.exp(delta / max(T, 1e-9)):
                    pool.append(nb)

        # (b) Local Beam: keep the best DISTINCT states of the shared pool
        if pool:
            pool.sort(key=lambda n: -n.value)
            chosen, seen = [], set()
            for n in pool:
                if n.state not in seen:                  # skip duplicates (keeps diversity)
                    seen.add(n.state)
                    chosen.append(n)
                    if len(chosen) == beam:
                        break
            # not enough survivors? refill with the best parents
            by_value = sorted(parents, key=lambda n: -n.value)
            k = 0
            while len(chosen) < beam:
                chosen.append(by_value[k % len(by_value)])
                k += 1
            fringe.clear()                               # the new beam REPLACES the old one
            fringe.extend(chosen)

        # (c) record the best ever (cooling happens through `schedule`)
        track_best(list(fringe))
        info["history"].append(info["best"].value)

    # The library's own main loop runs our expander `iters` times.
    _local_search(search, sa_beam_expander,
                  iterations_limit=max(1, iters),
                  fringe_size=beam,
                  random_initial_states=True,
                  stop_when_no_better=False)

    best_plan = np.array(info["best"].state, dtype=np.int64)
    return problem.to_result("SA + Local Beam", best_plan, start, info["history"],
                             extra=f"simpleai, T0={info['T0']:.1f}, beam={beam}, "
                                   f"paths={problem.P}")
