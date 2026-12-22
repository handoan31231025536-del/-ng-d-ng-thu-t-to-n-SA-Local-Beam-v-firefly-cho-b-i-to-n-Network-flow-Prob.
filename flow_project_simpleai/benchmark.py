"""
benchmark.py  --  COMPARING THE ALGORITHMS

Heuristics use randomness, so one run proves little. We run each many times
and report statistics, using the exact answer as the reference.
"""
import numpy as np

from exact import solve_exact
from firefly import firefly
from sa_beam import sa_local_beam


def benchmark(net, runs=10, sa_params=None, ff_params=None, seed0=100):
    """Run both heuristics `runs` times. Returns (exact_result, list_of_rows).

    Each row has: best, mean, std (of the flow value), gap (%), hit (% of runs
    that reached the true maximum), feasible (% of runs with no overload),
    time (seconds).  Bigger flow is better.
    """
    sa_params, ff_params = sa_params or {}, ff_params or {}
    exact = solve_exact(net)

    data = {"Exact (Edmonds-Karp)": ([exact.value], [exact.time], [True]),
            "SA + Local Beam": ([], [], []),
            "Firefly": ([], [], [])}
    for r in range(runs):
        for name, algo, params in (("SA + Local Beam", sa_local_beam, sa_params),
                                   ("Firefly", firefly, ff_params)):
            res = algo(net, seed=seed0 + r, **params)
            data[name][0].append(res.value)
            data[name][1].append(res.time)
            data[name][2].append(res.feasible)

    rows = []
    for name, (values, times, feas) in data.items():
        values = np.array(values, dtype=float)
        ok = np.array(feas)
        # An overloaded plan can claim a big flow but is useless, so the gap is
        # computed on VALID runs only. gap = how far BELOW the maximum we are.
        gap = ((exact.value - values[ok].mean()) / max(exact.value, 1) * 100
               if ok.any() else float("nan"))
        rows.append({"name": name,
                     "best": values.max(), "mean": values.mean(), "std": values.std(),
                     "gap": gap,
                     "hit": float(np.mean((values >= exact.value - 1e-9) & ok)) * 100,
                     "feasible": float(ok.mean()) * 100,
                     "time": float(np.mean(times))})
    return exact, rows
