"""
exact.py  --  THE "ANSWER KEY"

Edmonds-Karp, the classic exact method for maximum flow. It is guaranteed to
find the true maximum.

Idea in plain words:
  1. Look for ANY route from s to t that still has spare capacity on every
     edge. Use breadth-first search so we always take the route with the
     fewest edges.
  2. Send as much as that route can carry (its weakest link = bottleneck).
  3. Update the spare capacities and repeat until no such route exists.

To "undo" earlier choices when needed, every edge also gets a hidden REVERSE
edge (the "residual graph"): pushing flow forward creates spare capacity
backward, so a later route can take flow back.
"""
import time

from models import INF, Result


def _residual_graph(net):
    """Each edge i becomes two entries: 2*i (forward) and 2*i+1 (reverse)."""
    graph = [[] for _ in range(net.n)]   # graph[u] = entries leaving u
    to, cap = [], []
    for (u, v, c) in net.edges:
        graph[u].append(len(to)); to.append(v); cap.append(c)
        graph[v].append(len(to)); to.append(u); cap.append(0)
    return graph, to, cap


def max_flow(net):
    """Return (max_flow_value, flow_on_each_edge)."""
    graph, to, cap = _residual_graph(net)
    s, t = net.s, net.t
    total = 0

    while True:
        # --- breadth-first search for a route with spare capacity -----
        visited = [False] * net.n
        arrived_by = [-1] * net.n          # which entry we used to reach each node
        visited[s] = True
        queue, head = [s], 0
        while head < len(queue) and not visited[t]:
            u = queue[head]; head += 1
            for e in graph[u]:
                v = to[e]
                if cap[e] > 0 and not visited[v]:
                    visited[v] = True
                    arrived_by[v] = e
                    queue.append(v)
        if not visited[t]:                  # no route left -> we are done
            break

        # --- bottleneck = smallest spare capacity along the route ------
        push = INF
        v = t
        while v != s:
            e = arrived_by[v]
            push = min(push, cap[e])
            v = to[e ^ 1]                   # e^1 is the paired entry; its target is the tail node
        # --- send it ---------------------------------------------------
        v = t
        while v != s:
            e = arrived_by[v]
            cap[e] -= push
            cap[e ^ 1] += push
            v = to[e ^ 1]
        total += push

    # Flow on edge i = capacity that appeared on its reverse entry.
    edge_flow = [cap[2 * i + 1] for i in range(len(net.edges))]
    return int(total), edge_flow


def max_flow_value(net):
    """Just the number: the most the map can carry from s to t."""
    return max_flow(net)[0]


def solve_exact(net):
    """Run Edmonds-Karp and package the answer as a Result."""
    t0 = time.perf_counter()
    value, edge_flow = max_flow(net)
    return Result("Exact (Edmonds-Karp)", value=value, feasible=True,
                  edge_flow=edge_flow, time=time.perf_counter() - t0,
                  evals=0, history=[value])
