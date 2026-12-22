"""
paths.py  --  LISTING THE CANDIDATE PATHS

The metaheuristics do not choose flow edge by edge. They choose HOW MANY UNITS
GO ON EACH PATH, from a fixed list of candidate paths made here.

A path is stored as a tuple of EDGE NUMBERS, e.g. (0, 4, 7) means:
use edge 0, then edge 4, then edge 7 (together they lead from s to t).

The list comes from two sources:
  A) the K paths with the FEWEST EDGES
  B) paths that are short under RANDOM edge weights (several random trials)
     -> gives variety, so the list contains routes that avoid each other's
        bottlenecks. (Without variety, every path might squeeze through the
        same edge and the maximum flow could not be reached.)
Note: neither source looks at capacities, so the list does not "peek" at the
real answer.
"""
import heapq

import numpy as np

from models import INF


def k_shortest_paths(net, weights, K, max_expand=200000):
    """Up to K simple s->t paths, shortest first, as (length, edge_tuple).

    `weights[i]` is the length of edge i. A* search: always expand the partial
    path with the smallest (length so far + shortest possible length still to
    go). The "still to go" part h[v] comes from Dijkstra run backwards from t.
    """
    out_edges = [[] for _ in range(net.n)]   # out_edges[u] = (edge_id, v, weight)
    in_edges = [[] for _ in range(net.n)]    # in_edges[v]  = (u, weight)
    for i, (u, v, cap) in enumerate(net.edges):
        out_edges[u].append((i, v, weights[i]))
        in_edges[v].append((u, weights[i]))

    h = [INF] * net.n                        # h[v] = shortest length from v to t
    h[net.t] = 0
    heap = [(0, net.t)]
    while heap:
        d, v = heapq.heappop(heap)
        if d > h[v]:
            continue
        for u, w in in_edges[v]:
            if d + w < h[u]:
                h[u] = d + w
                heapq.heappush(heap, (h[u], u))

    found = []
    heap = [(h[net.s], 0, net.s, (net.s,), ())]   # (g+h, g, node, nodes_visited, edges)
    expanded = 0
    while heap and len(found) < K and expanded < max_expand:
        _, g, v, visited, edges = heapq.heappop(heap)
        expanded += 1
        if v == net.t:
            found.append((g, edges))
            continue
        for edge_id, w_node, w in out_edges[v]:
            if w_node in visited or h[w_node] == INF:   # no loops, no dead ends
                continue
            heapq.heappush(heap, (g + w + h[w_node], g + w, w_node,
                                  visited + (w_node,), edges + (edge_id,)))
    return found


def build_path_set(net, K=40, diverse_trials=20):
    """The final list of candidate paths as (number_of_edges, edge_tuple)."""
    E = len(net.edges)
    known = {edges for _, edges in k_shortest_paths(net, [1] * E, K)}   # source A

    rng = np.random.default_rng(12345)       # fixed -> same list every time
    for _ in range(diverse_trials):                                      # source B
        weights = rng.integers(1, 11, size=E).tolist()
        for _, edges in k_shortest_paths(net, weights, max(1, K // 2)):
            known.add(edges)
    return sorted((len(edges), edges) for edges in known)
