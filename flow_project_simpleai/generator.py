"""
generator.py  --  MAKING A RANDOM MAP

Creates a random network so we can test the algorithms on many situations.
"""
import numpy as np

from models import Network


def generate_network(n=8, m=20, seed=0, max_cap=10, tight=True):
    """Build a random directed graph.

    n, m     : number of nodes and (approximately) number of edges
    seed     : same seed -> same graph (so experiments can be repeated)
    max_cap  : biggest capacity an edge can get
    tight    : True  = capacities are cut roughly in half (narrow roads, the
                       flow is limited by many bottlenecks -> harder to tell
                       which routes to fill)
               False = bigger capacities
    """
    rng = np.random.default_rng(seed)
    n = max(n, 3)
    m = max(m, n)
    s, t = 0, n - 1
    edges, used = [], set()

    def add_edge(u, v):
        u, v = int(u), int(v)                 # plain ints (JSON cannot save NumPy ints)
        if u == v or (u, v) in used:          # no self-loops, no duplicates
            return
        cap = int(rng.integers(1, max_cap + 1))
        if tight:
            cap = max(1, cap // 2 + 1)
        used.add((u, v))
        edges.append((u, v, cap))

    # 1) A "backbone" s -> (all middle nodes in random order) -> t,
    #    so at least one path from s to t always exists.
    middle = list(rng.permutation(np.arange(1, n - 1)))
    chain = [s] + middle + [t]
    for a, b in zip(chain, chain[1:]):
        add_edge(a, b)

    # 2) Add random extra edges until we have about m of them.
    tries = 0
    while len(edges) < m and tries < m * 50:
        tries += 1
        u, v = int(rng.integers(0, n)), int(rng.integers(0, n))
        if v == s or u == t:                  # nothing enters s or leaves t
            continue
        add_edge(u, v)

    return Network(n, s, t, edges)
