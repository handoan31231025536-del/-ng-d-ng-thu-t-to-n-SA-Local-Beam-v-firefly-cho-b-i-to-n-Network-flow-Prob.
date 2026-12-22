"""
sa_beam.py  --  SIMULATED ANNEALING + LOCAL BEAM SEARCH, COMBINED

ONE loop, with both ideas working together:

  LOCAL BEAM : keep several plans (the "beam"); each makes several neighbors;
               all accepted neighbors go into ONE shared pool; the best
               plans in the pool become the next beam.
  SA         : a neighbor is allowed into the pool only if it passes the
               METROPOLIS RULE (always if better; if worse, with probability
               e^(-delta/T)). T (temperature) shrinks every round.

Hot  (early) : many worse neighbors get in -> the beam stays varied, explores.
Cold (late)  : almost none get in           -> the beam settles on the best area.
"""
import math
import time

import numpy as np

from problem import FlowProblem


def sa_local_beam(net, beam=8, nbrs=6, iters=300, cooling=0.985, K=40,
                  seed=None, T0=None):
    """
    beam    : how many plans we keep each round (beam width)
    nbrs    : neighbors generated per plan, per round
    iters   : number of rounds
    cooling : T is multiplied by this after every round (0.985 = cool slowly)
    K       : number of candidate paths
    T0      : starting temperature (None = estimate it automatically)
    """
    start = time.perf_counter()
    problem = FlowProblem(net, K)
    rng = np.random.default_rng(seed)

    # ---- 1. starting beam: `beam` random plans -------------------------
    states = [problem.random_alloc(rng) for _ in range(beam)]
    scores = [problem.fitness(s) for s in states]

    # ---- 2. starting temperature ---------------------------------------
    # Rule of thumb: T0 ~ the typical size of a score change, so that at the
    # start a typical worse move is accepted fairly often.
    if T0 is None:
        changes = []
        for s, f in zip(states, scores):
            for _ in range(5):
                nb = problem.neighbor(s, rng, max(1, problem.upper // 3))
                changes.append(abs(problem.fitness(nb) - f))
        T0 = max(float(np.mean(changes)), 1.0)
    T = T0

    # The beam can move uphill while hot, so remember the best plan EVER seen.
    i = int(np.argmin(scores))
    best, best_score = states[i].copy(), scores[i]
    history = [-best_score]          # history = flow minus penalty (bigger = better)

    # ---- 3. main loop ---------------------------------------------------
    for _ in range(iters):
        # Step size shrinks with T: big jumps when hot, tiny tweaks when cold.
        max_step = max(1, int(round(problem.upper * 0.3 * T / T0)))

        # (a) every plan in the beam makes neighbors; SA filter decides entry
        pool = []                                   # list of (score, plan)
        for state, score in zip(states, scores):
            for _ in range(nbrs):
                cand = problem.neighbor(state, rng, max_step)
                cand_score = problem.fitness(cand)
                delta = cand_score - score          # compare with its OWN parent
                if delta <= 0 or rng.random() < math.exp(-delta / max(T, 1e-9)):
                    pool.append((cand_score, cand))

        # (b) Local Beam: keep the best distinct plans of the shared pool
        if pool:
            pool.sort(key=lambda item: item[0])
            seen, new_states, new_scores = set(), [], []
            for cand_score, cand in pool:
                key = cand.tobytes()                # skip duplicates (keeps diversity)
                if key in seen:
                    continue
                seen.add(key)
                new_states.append(cand)
                new_scores.append(cand_score)
                if len(new_states) == beam:
                    break
            # not enough survivors? refill with the best plans from last round
            order = np.argsort(scores)
            k = 0
            while len(new_states) < beam:
                new_states.append(states[order[k % len(order)]])
                new_scores.append(scores[order[k % len(order)]])
                k += 1
            states, scores = new_states, new_scores

        # (c) record the best ever, then cool down
        i = int(np.argmin(scores))
        if scores[i] < best_score:
            best, best_score = states[i].copy(), scores[i]
        history.append(-best_score)
        T *= cooling

    return problem.to_result("SA + Local Beam", best, start, history,
                             extra=f"T0={T0:.1f}, beam={beam}, paths={problem.P}")
